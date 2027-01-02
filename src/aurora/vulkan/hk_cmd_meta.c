/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "aurora/compiler/agx_nir_texture.h"
#include "aurora/libagx/compression_subtile.h"
#include "aurora/libagx/libagx.h"
#include "util/format/u_format.h"
#include "util/format/u_formats.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"
#include "util/u_math.h"
#include "vulkan/vulkan_core.h"
#include "agx_pack.h"
#include "hk_buffer.h"
#include "hk_buffer_view.h"
#include "hk_cmd_buffer.h"
#include "hk_copy_opt.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_draw_coverage.h"
#include "hk_entrypoints.h"
#include "hk_fs2cs.h"
#include "hk_agx3b_compression.h"
#include "hk_agx3b_decompress.h"
#include "hk_agx3b_meta_copy_core.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_nir_sampler_bias.h"
#include "hk_pass_merge.h"
#include "hk_physical_device.h"

#include "layout.h"
#include "libagx_dgc.h"
#include "libagx_shaders.h"
#include "nir_builder.h"
#include "nir_builder_opcodes.h"
#include "nir_format_convert.h"
#include "shader_enums.h"
#include "vk_enum_to_str.h"
#include "vk_format.h"
#include "vk_meta.h"
#include "vk_pipeline.h"

/* For block based blit kernels, we hardcode the maximum tile size which we can
 * always achieve. This simplifies our life.
 */
#define TILE_WIDTH  32
#define TILE_HEIGHT 32

/* The block-based copy kernel stages the destination tile in the workgroup
 * imageblock (st_tile). G18G has no compute imageblock encoding, so it copies
 * through plain image stores; only non-1D, single-sample images qualify
 * either way. */
static bool
hk_meta_copy_block_based(struct vk_command_buffer *vk_cmd,
                         const struct vk_image *image)
{
   struct hk_cmd_buffer *cmd = container_of(vk_cmd, struct hk_cmd_buffer, vk);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   return !agx_chip_is_agx3d(dev->dev.chip) &&
          image->image_type != VK_IMAGE_TYPE_1D && image->samples == 1;
}

static VkResult
hk_cmd_bind_map_buffer(struct vk_command_buffer *vk_cmd,
                       struct vk_meta_device *meta, VkBuffer _buffer,
                       void **map_out)
{
   struct hk_cmd_buffer *cmd = container_of(vk_cmd, struct hk_cmd_buffer, vk);
   VK_FROM_HANDLE(hk_buffer, buffer, _buffer);

   assert(buffer->vk.size < UINT_MAX);
   struct agx_ptr T = hk_pool_alloc(cmd, buffer->vk.size, 16);
   if (unlikely(T.cpu == NULL))
      return VK_ERROR_OUT_OF_POOL_MEMORY;

   assert(buffer->vk.device_address == 0);
   buffer->vk.device_address = T.gpu;
   *map_out = T.cpu;
   return VK_SUCCESS;
}

VkResult
hk_device_init_meta(struct hk_device *dev)
{
   VkResult result = vk_meta_device_init(&dev->vk, &dev->meta);
   if (result != VK_SUCCESS)
      return result;

   dev->meta.use_gs_for_layer = false;
   dev->meta.use_layer_output = true;
   dev->meta.use_view_relative_3d_layer = agx_chip_native_agx3(dev->dev.chip);
   /* hk never uses layered rendering for meta, so a one-layer attachment
    * view always renders Layer 0: the specialization holds on every chip. */
   dev->meta.specialize_single_layer_buffer_upload = true;
   /* Export stencil in one draw across all chips, which also resolves depth
    * and stencil together (1.50 to 0.48 ms for a 2x D32S8 at 3456x2234). */
   dev->meta.use_stencil_export = true;
   /* A scaled image is read through an exact integer descriptor or a
    * filterable normalized one depending on whether the sampler filters, so
    * a blit source has to arrive together with its sampler for the driver to
    * choose.  See hk_descriptor_set.c. */
   dev->meta.use_combined_blit_descriptors =
      agx_chip_native_agx3(dev->dev.chip);
   dev->meta.use_masked_rgba8_buffer_unpack =
      agx_chip_agx3_path(dev->dev.chip);
   dev->meta.resolve_rgba8_4x_half_up =
      agx_chip_isa_encoding(dev->dev.chip) == AGX_ISA_ENCODING_AGX2 &&
      agx_chip_command_stream_generation(dev->dev.chip) == AGX_CS_GENERATION_AGX2;
   dev->meta.use_rect_list_pipeline = true;
   dev->meta.cmd_bind_map_buffer = hk_cmd_bind_map_buffer;
   dev->meta.max_bind_map_buffer_size_B = 64 * 1024;
   dev->meta.buffer_access.max_fill_chunk_size =
      agx_chip_agx3_path(dev->dev.chip) ? 16 : 0;

   for (unsigned i = 0; i < VK_META_BUFFER_CHUNK_SIZE_COUNT; ++i) {
      dev->meta.buffer_access.optimal_wg_size[i] = 64;
   }

   return VK_SUCCESS;
}

void
hk_device_finish_meta(struct hk_device *dev)
{
   vk_meta_device_finish(&dev->vk, &dev->meta);
}

/* A push descriptor set without the bytes its layout does not use */
static void
hk_copy_push_descriptor_set(struct hk_push_descriptor_set *dst,
                            const struct hk_push_descriptor_set *src)
{
   memcpy(dst->layout_hash, src->layout_hash, sizeof(dst->layout_hash));
   dst->immutable_samplers_hash = src->immutable_samplers_hash;
   dst->layout_flags = src->layout_flags;
   dst->size = src->size;
   dst->vs_img_bloom = src->vs_img_bloom;
   dst->gfx_img_bloom = src->gfx_img_bloom;
   dst->gfx_img_alias_bloom = src->gfx_img_alias_bloom;
   dst->cs_img_bloom = src->cs_img_bloom;
   dst->cs_storage_img_bloom = src->cs_storage_img_bloom;
   dst->vs_img_alias_state = src->vs_img_alias_state;
   dst->gfx_img_alias_state = src->gfx_img_alias_state;
   dst->cs_img_alias_state = src->cs_img_alias_state;
   dst->cs_storage_img_alias_state = src->cs_storage_img_alias_state;
   dst->vs_img_unsafe = src->vs_img_unsafe;
   dst->gfx_img_unsafe = src->gfx_img_unsafe;
   dst->gfx_img_alias_unsafe = src->gfx_img_alias_unsafe;
   dst->cs_img_unsafe = src->cs_img_unsafe;
   dst->cs_storage_img_unsafe = src->cs_storage_img_unsafe;
   dst->gfx_img_view_bloom = src->gfx_img_view_bloom;
   memcpy(dst->gfx_att_imgs, src->gfx_att_imgs, sizeof(dst->gfx_att_imgs));
   dst->gfx_att_img_count = src->gfx_att_img_count;
   dst->gfx_img_view_unsafe = src->gfx_img_view_unsafe;
   dst->has_alias_fd = src->has_alias_fd;
   dst->has_sparse_residency_writable_buf =
      src->has_sparse_residency_writable_buf;
   dst->has_minmax_sampler = src->has_minmax_sampler;
   dst->border_sampler_flags = src->border_sampler_flags;
   if (src->size > dst->dirty_size)
      dst->dirty_size = src->size;
   hk_push_descriptor_set_reset_upload(dst);
   memcpy(dst->data, src->data, src->size);
}

void
hk_meta_begin(struct hk_cmd_buffer *cmd, struct hk_meta_save *save,
              VkPipelineBindPoint bind_point)
{
   struct hk_descriptor_state *desc = hk_get_descriptors_state(cmd, bind_point);
   save->in_meta = cmd->in_meta;
   save->pipeline_shader_stages = cmd->vk.pipeline_shader_stages;

   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      save->dynamic = cmd->vk.dynamic_graphics_state;
      save->_dynamic_vi = cmd->state.gfx._dynamic_vi;
      save->_dynamic_sl = cmd->state.gfx._dynamic_sl;

      static_assert(sizeof(cmd->state.gfx.shaders) == sizeof(save->shaders));
      memcpy(save->shaders, cmd->state.gfx.shaders, sizeof(save->shaders));
      save->folded_gs = cmd->state.gfx.folded_gs;
      cmd->state.gfx.folded_gs = false;

      /* Pause queries */
      save->occlusion = cmd->state.gfx.occlusion.mode;
      cmd->state.gfx.occlusion.mode = AGX_VISIBILITY_MODE_NONE;
      cmd->state.gfx.dirty |= HK_DIRTY_OCCLUSION;

      save->pipeline_stats_flags = desc->root.draw.pipeline_stats_flags;
      desc->root.draw.pipeline_stats_flags = 0;
      hk_root_mark_dirty(desc);
   } else {
      save->shaders[MESA_SHADER_COMPUTE] = cmd->state.cs.shader;
   }

   save->vb0 = cmd->state.gfx.vb[0];

   save->desc0 = desc->sets[0];
   save->desc0_update_seq = desc->set_update_seq[0];
   save->has_push_desc0 = desc->push[0];
   save->push_active0 = !!(desc->push_active & BITFIELD_BIT(0));
   save->buffer_active0 = !!(desc->buffer_active & BITFIELD_BIT(0));
   save->minmax_set0 = !!(desc->minmax_sets_mask & BITFIELD_BIT(0));
   save->border_set0 = !!(desc->border_sets_mask & BITFIELD_BIT(0));
   save->deferred_rgba4_set0 =
      !!(desc->deferred_rgba4_sets_mask & BITFIELD_BIT(0));
   save->embedded_samplers0 = !!(desc->embedded_samplers_mask & BITFIELD_BIT(0));
   save->buffer_set0 = desc->root.sets[0];
   save->buffer_set_size0 = desc->set_sizes[0];
   if (save->has_push_desc0) {
      /* Saved off the stack, and only the bytes the layout uses: a push set
       * can be HK_PUSH_DESCRIPTOR_SET_SIZE, and meta operations nest. */
      const struct hk_push_descriptor_set *src = desc->push[0];
      const size_t bytes = ALIGN_POT(
         offsetof(struct hk_push_descriptor_set, data) + src->size, 8);
      save->push_desc0_offset = cmd->meta_push_saves.size;
      void *dst = util_dynarray_grow_bytes(&cmd->meta_push_saves, 1, bytes);
      if (dst != NULL) {
         ((struct hk_push_descriptor_set *)dst)->dirty_size = 0;
         hk_copy_push_descriptor_set(dst, src);
         desc->push[0]->has_minmax_sampler = false;
         desc->push[0]->border_sampler_flags = 0;
      } else {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         save->has_push_desc0 = false;
      }
   }
   desc->minmax_sets_mask &= (uint16_t)~BITFIELD_BIT(0);
   desc->border_sets_mask &= (uint16_t)~BITFIELD_BIT(0);
   desc->deferred_rgba4_sets_mask &= (uint16_t)~BITFIELD_BIT(0);
   desc->embedded_samplers_mask &= (uint16_t)~BITFIELD_BIT(0);

   static_assert(sizeof(save->push) == sizeof(desc->root.push));
   memcpy(save->push, desc->root.push, sizeof(save->push));

   cmd->in_meta = true;
}

static void
hk_meta_init_render(struct hk_cmd_buffer *cmd,
                    struct vk_meta_rendering_info *info)
{
   const struct hk_rendering_state *render = &cmd->state.gfx.render;

   *info = (struct vk_meta_rendering_info){
      .samples = MAX2(render->tilebuffer.nr_samples, 1),
      .view_mask = render->view_mask,
      .color_attachment_count = render->color_att_count,
      .depth_attachment_format = hk_render_has_active_depth(render)
                                    ? render->depth_att.vk_format
                                    : VK_FORMAT_UNDEFINED,
      .stencil_attachment_format = hk_render_has_active_stencil(render)
                                      ? render->stencil_att.vk_format
                                      : VK_FORMAT_UNDEFINED,
   };
   for (uint32_t a = 0; a < render->color_att_count; a++) {
      info->color_attachment_formats[a] =
         (render->active_color_mask & BITFIELD_BIT(a))
            ? render->color_att[a].vk_format
            : VK_FORMAT_UNDEFINED;
      info->color_attachment_write_masks[a] =
         VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
   }
}

/* The push set 0 that hk_meta_begin() saved */
static const struct hk_push_descriptor_set *
hk_meta_saved_push_desc0(const struct hk_cmd_buffer *cmd,
                         const struct hk_meta_save *save)
{
   return (const void *)((const uint8_t *)cmd->meta_push_saves.data +
                         save->push_desc0_offset);
}

void
hk_meta_end(struct hk_cmd_buffer *cmd, struct hk_meta_save *save,
            VkPipelineBindPoint bind_point)
{
   struct hk_descriptor_state *desc = hk_get_descriptors_state(cmd, bind_point);
   hk_root_mark_dirty(desc);

   desc->buffer_active &= ~BITFIELD_BIT(0);
   desc->dynbuf_valid_mask &= (uint16_t)~BITFIELD_BIT(0);
   if (save->buffer_active0) {
      /* Set 0 came from a descriptor buffer: rebind its address. A push
       * descriptor set the application pushed earlier stays inactive. */
      if (save->has_push_desc0)
         hk_copy_push_descriptor_set(desc->push[0],
                                     hk_meta_saved_push_desc0(cmd, save));
      else if (desc->push[0])
         hk_push_descriptor_set_reset_upload(desc->push[0]);
      desc->sets[0] = NULL;
      desc->set_update_seq[0] = 0;
      desc->bound_sets_mask &= (uint16_t)~BITFIELD_BIT(0);
      desc->uab_sets_mask &= (uint16_t)~BITFIELD_BIT(0);
      desc->uab_no_minmax_sampler_sets_mask &= (uint16_t)~BITFIELD_BIT(0);
      desc->uab_no_border_sampler_sets_mask &= (uint16_t)~BITFIELD_BIT(0);
      desc->root.sets[0] = save->buffer_set0;
      desc->set_sizes[0] = save->buffer_set_size0;
      desc->sets_dirty |= BITFIELD_BIT(0);
      desc->fast_sets_dirty |= (uint16_t)BITFIELD_BIT(0);
      desc->push_dirty &= ~BITFIELD_BIT(0);
      desc->push_active &= ~BITFIELD_BIT(0);
      desc->buffer_active |= BITFIELD_BIT(0);
   } else if (save->desc0) {
      if (save->has_push_desc0)
         hk_copy_push_descriptor_set(desc->push[0],
                                     hk_meta_saved_push_desc0(cmd, save));
      else if (desc->push[0])
         hk_push_descriptor_set_reset_upload(desc->push[0]);
      desc->sets[0] = save->desc0;
      desc->set_update_seq[0] = save->desc0_update_seq;
      desc->bound_sets_mask |= (uint16_t)BITFIELD_BIT(0);
      if (unlikely(hk_descriptor_set_layout_allows_update_after_bind(
              save->desc0->layout))) {
         desc->uab_sets_mask |= (uint16_t)BITFIELD_BIT(0);
         if (!hk_descriptor_set_layout_allows_uab_minmax_samplers(
                save->desc0->layout))
            desc->uab_no_minmax_sampler_sets_mask |= (uint16_t)BITFIELD_BIT(0);
         else
            desc->uab_no_minmax_sampler_sets_mask &= (uint16_t)~BITFIELD_BIT(0);
         if (!hk_descriptor_set_layout_allows_uab_border_samplers(
                save->desc0->layout))
            desc->uab_no_border_sampler_sets_mask |= (uint16_t)BITFIELD_BIT(0);
         else
            desc->uab_no_border_sampler_sets_mask &= (uint16_t)~BITFIELD_BIT(0);
      } else {
         desc->uab_sets_mask &= (uint16_t)~BITFIELD_BIT(0);
         desc->uab_no_minmax_sampler_sets_mask &= (uint16_t)~BITFIELD_BIT(0);
         desc->uab_no_border_sampler_sets_mask &= (uint16_t)~BITFIELD_BIT(0);
      }
      desc->root.sets[0] = hk_descriptor_set_addr(save->desc0);
      /* The meta push flush also set set_sizes[0], which dispatch reads. */
      desc->set_sizes[0] = save->desc0->size;
      desc->sets_dirty |= BITFIELD_BIT(0);
      desc->fast_sets_dirty |= (uint16_t)BITFIELD_BIT(0);
      desc->push_dirty &= ~BITFIELD_BIT(0);
      desc->push_active &= ~BITFIELD_BIT(0);
   } else if (save->has_push_desc0) {
      desc->bound_sets_mask &= (uint16_t)~BITFIELD_BIT(0);
      desc->uab_sets_mask &= (uint16_t)~BITFIELD_BIT(0);
      desc->uab_no_minmax_sampler_sets_mask &= (uint16_t)~BITFIELD_BIT(0);
      desc->uab_no_border_sampler_sets_mask &= (uint16_t)~BITFIELD_BIT(0);
      hk_copy_push_descriptor_set(desc->push[0],
                                  hk_meta_saved_push_desc0(cmd, save));
      desc->push_dirty |= BITFIELD_BIT(0);
      if (save->push_active0)
         desc->push_active |= BITFIELD_BIT(0);
      else
         desc->push_active &= ~BITFIELD_BIT(0);
   } else {
      desc->bound_sets_mask &= (uint16_t)~BITFIELD_BIT(0);
      desc->uab_sets_mask &= (uint16_t)~BITFIELD_BIT(0);
      desc->uab_no_minmax_sampler_sets_mask &= (uint16_t)~BITFIELD_BIT(0);
      desc->uab_no_border_sampler_sets_mask &= (uint16_t)~BITFIELD_BIT(0);
      if (desc->push[0])
         hk_push_descriptor_set_reset_upload(desc->push[0]);
      desc->push_active &= ~BITFIELD_BIT(0);
   }
   if (save->minmax_set0)
      desc->minmax_sets_mask |= (uint16_t)BITFIELD_BIT(0);
   else
      desc->minmax_sets_mask &= (uint16_t)~BITFIELD_BIT(0);
   if (save->border_set0)
      desc->border_sets_mask |= (uint16_t)BITFIELD_BIT(0);
   else
      desc->border_sets_mask &= (uint16_t)~BITFIELD_BIT(0);
   if (save->deferred_rgba4_set0)
      desc->deferred_rgba4_sets_mask |= (uint16_t)BITFIELD_BIT(0);
   else
      desc->deferred_rgba4_sets_mask &= (uint16_t)~BITFIELD_BIT(0);
   if (save->embedded_samplers0)
      desc->embedded_samplers_mask |= (uint16_t)BITFIELD_BIT(0);
   else
      desc->embedded_samplers_mask &= (uint16_t)~BITFIELD_BIT(0);
   desc->non_push_generation++;
   desc->non_dynbuf_generation++;

   /* Nested meta operations end in the reverse order they begin, so this
    * save is the last one stacked. */
   if (save->has_push_desc0) {
      assert(save->push_desc0_offset < cmd->meta_push_saves.size);
      cmd->meta_push_saves.size = save->push_desc0_offset;
   }

   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      /* Restore the dynamic state */
      cmd->vk.last_graphics_pipeline = NULL;
      assert(save->dynamic.vi == &cmd->state.gfx._dynamic_vi);
      assert(save->dynamic.ms.sample_locations == &cmd->state.gfx._dynamic_sl);
      /* The generation must not go back with the state it describes.
       * Restoring it would let the next meta operation, which repeats the
       * same state changes from the same starting point, reach the very
       * generation an earlier one had: a bind tail prepared for that earlier
       * operation then "matches" with stale viewport/scissor state (two
       * vkCmdClearAttachments rectangles in one dynamic-rendering instance
       * split by a barrier drew the second one through the first's
       * viewport). Everything restored is dirty below anyway. */
      const uint64_t generation = cmd->vk.dynamic_graphics_state.generation;
      cmd->vk.dynamic_graphics_state = save->dynamic;
      cmd->vk.dynamic_graphics_state.generation = generation + 1;
      cmd->state.gfx._dynamic_vi = save->_dynamic_vi;
      cmd->state.gfx._dynamic_sl = save->_dynamic_sl;
      memcpy(cmd->vk.dynamic_graphics_state.dirty,
             cmd->vk.dynamic_graphics_state.set,
             sizeof(cmd->vk.dynamic_graphics_state.set));

      for (uint32_t stage = 0; stage < ARRAY_SIZE(save->shaders); stage++) {
         hk_cmd_bind_graphics_shader(cmd, stage, save->shaders[stage]);
      }
      if (cmd->state.gfx.folded_gs != save->folded_gs) {
         cmd->state.gfx.folded_gs = save->folded_gs;
         cmd->state.gfx.shaders_dirty |= BITFIELD_BIT(MESA_SHADER_GEOMETRY);
      }

      hk_cmd_bind_vertex_buffer(cmd, 0, save->vb0);

      /* Restore queries */
      cmd->state.gfx.occlusion.mode = save->occlusion;
      cmd->state.gfx.dirty |= HK_DIRTY_OCCLUSION;

      desc->root.draw.pipeline_stats_flags = save->pipeline_stats_flags;
      hk_root_mark_dirty(desc);
   } else {
      hk_cmd_bind_compute_shader(cmd, save->shaders[MESA_SHADER_COMPUTE]);
   }

   memcpy(desc->root.push, save->push, sizeof(save->push));
   cmd->in_meta = save->in_meta;

   /* The meta pipeline's bind recorded every stage it bound as bound from a
    * pipeline. The state restored above is the application's, so restore
    * that record too: otherwise the application's next vkCmdBindShadersEXT,
    * even of only the task and mesh stages, unbinds the "pipeline" and with
    * it every graphics shader object restored here. */
   cmd->vk.pipeline_shader_stages = save->pipeline_shader_stages;
}

void
hk_cmd_reserve_compute_attachments(struct hk_cmd_buffer *cmd,
                                   const struct drm_asahi_attachment *spans,
                                   uint32_t count)
{
   struct hk_cs *cs = cmd->current_cs.cs;
   if (!cs || !cs->compute_attachments.count || !count || cmd->sync.pin_cs ||
       cs->g18_dispatch_sealed)
      return;

   const uint32_t limit = hk_compute_attachment_limit(hk_cmd_buffer_device(cmd));
   if (!limit)
      return;

   if (hk_drm_attachment_set_can_add(&cs->compute_attachments, spans, count,
                                     limit))
      return;

   const bool keep_dep =
      cs->stats.cmds > 0 || cs->stats.flushes > 0 ||
      cs->imm_writes.size > 0 || cs->query_reset_pending ||
      cs->timestamp.end.handle || cs->timestamp.start.handle;
   const enum hk_sync_sq cs_sq = hk_sync_sq(cs);
   hk_cmd_buffer_end_compute(cmd);
   if (!keep_dep || vk_command_buffer_has_error(&cmd->vk))
      return;

   struct hk_cs *next = hk_cmd_buffer_get_cs(cmd, true);
   if (next) {
      struct hk_sync_dep dep[HK_SYNC_NUM_SQ] = {0};
      dep[cs_sq].cut = cs;
      hk_sync_apply_dep(cmd, next, dep);
   }
}

static inline void
hk_meta_reserve_compute_attachments(struct hk_cmd_buffer *cmd,
                                    const struct drm_asahi_attachment *spans,
                                    uint32_t count)
{
   hk_cmd_reserve_compute_attachments(cmd, spans, count);
}

static inline void
hk_meta_reserve_compute_attachment(struct hk_cmd_buffer *cmd,
                                   uint64_t pointer, uint64_t size)
{
   hk_cmd_reserve_compute_attachment(cmd, pointer, size);
}

static inline void
hk_meta_reserve_compute_attachment_pair(struct hk_cmd_buffer *cmd,
                                        uint64_t a_ptr, uint64_t a_size,
                                        uint64_t b_ptr, uint64_t b_size)
{
   const struct drm_asahi_attachment spans[2] = {
      {.pointer = a_ptr, .size = a_size},
      {.pointer = b_ptr, .size = b_size},
   };
   hk_meta_reserve_compute_attachments(cmd, spans, 2);
}

static inline void
hk_meta_record_compute_attachment(struct hk_cmd_buffer *cmd,
                                  uint64_t pointer, uint64_t size)
{
   if (size && cmd->current_cs.cs)
      hk_drm_attachment_set_add(&cmd->current_cs.cs->compute_attachments,
                                pointer, size);
}

static inline void
hk_meta_record_compute_attachment_pair(struct hk_cmd_buffer *cmd,
                                       uint64_t a_ptr, uint64_t a_size,
                                       uint64_t b_ptr, uint64_t b_size)
{
   hk_meta_record_compute_attachment(cmd, a_ptr, a_size);
   hk_meta_record_compute_attachment(cmd, b_ptr, b_size);
}

void
hk_g17p_meta_fill_addr(struct hk_cmd_buffer *cmd, struct hk_cs **target,
                       uint64_t address, uint64_t size, uint32_t value)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!agx_chip_uses_indexed_sampler_path(dev->dev.chip) || !target || !address ||
       ((address | size) & 3)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   /* vk_meta dispatches into current_cs.cs.  Select the caller's exact CDM
    * stream for the duration of this internal dispatch so a post-graphics
    * availability store cannot migrate ahead of its producing VDM stream. */
   struct hk_cs *saved = NULL;
   const bool redirect = target != &cmd->current_cs.cs;
   const bool pinned = cmd->sync.pin_cs;
   if (redirect) {
      saved = cmd->current_cs.cs;
      cmd->current_cs.cs = *target;
      /* The caller chose this exact stream; dependency tracking must not
       * replace it with a later one. */
      cmd->sync.pin_cs = true;
   }

   /* Carriers flushed during compute stream acquisition (hk_cmd_buffer_get_cs)
    * invoke this helper after the application dispatch already populated
    * root.cs (base_group, group_count_addr, sparse map). Preserve root.cs
    * across the internal meta fill so those dispatch parameters survive. */
   struct hk_descriptor_state *cs_desc = &cmd->state.cs.descriptors;
   uint8_t saved_root_cs[sizeof(cs_desc->root.cs)];
   memcpy(saved_root_cs, &cs_desc->root.cs, sizeof(saved_root_cs));

   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
   if (size)
      hk_meta_reserve_compute_attachment(cmd, address, size);
   vk_meta_fill_buffer_addr(&cmd->vk, &dev->meta, address, size, value);
   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
   memcpy(&cs_desc->root.cs, saved_root_cs, sizeof(saved_root_cs));
   hk_root_mark_dirty(cs_desc);
   if (size && cmd->current_cs.cs)
      hk_drm_attachment_set_add(&cmd->current_cs.cs->compute_attachments,
                                address, size);

   if (redirect) {
      *target = cmd->current_cs.cs;
      cmd->current_cs.cs = saved;
      cmd->sync.pin_cs = pinned;
   }
}

enum hk_meta_object_key_type {
   HK_META_OBJECT_KEY_SPARSE_BUFFER_COPY = VK_META_OBJECT_KEY_DRIVER_OFFSET,
   HK_META_OBJECT_KEY_SPARSE_BUFFER_COPY_WINDOW,
   HK_META_OBJECT_KEY_SPARSE_BUFFER_COPY_BATCH,
   HK_META_OBJECT_KEY_BLOCK_COPY,
   HK_META_OBJECT_KEY_G17P_MIP,
   HK_META_OBJECT_KEY_G17P_BLOCK_MIP,
   HK_META_OBJECT_KEY_G17P_BLOCK_UPLOAD,
   HK_META_OBJECT_KEY_AGX3_GEN10_MIP,
   HK_META_OBJECT_KEY_G17P_BUFFER_FILL_PBE,
   HK_META_OBJECT_KEY_G17P_BUFFER_COPY_PBE,
   HK_META_OBJECT_KEY_G17P_TILED_UPLOAD,
   HK_META_OBJECT_KEY_G17P_TILED_UPLOAD_BATCH,
   HK_META_OBJECT_KEY_AGX3_COMPRESSED_BUF2IMG,
   HK_META_OBJECT_KEY_BUFFER_COPY_BATCH,
   HK_META_OBJECT_KEY_M5_R11_COPY,
   HK_META_OBJECT_KEY_G17P_COMP_SRC_COPY,
   HK_META_OBJECT_KEY_1TO1_BLOCK_BLIT,
   HK_META_OBJECT_KEY_1TO1_GEN10_BLIT,
   HK_META_OBJECT_KEY_1TO1_RAW_BLIT,
   HK_META_OBJECT_KEY_AGX3_GEN10_COPY_IMAGE,
   HK_META_OBJECT_KEY_AGX3_GEN10_BLIT_IMAGE,
   HK_META_OBJECT_KEY_G17P_BLOCK_COPY_IMAGE,
   HK_META_OBJECT_KEY_G17P_BLOCK_RESOLVE_IMAGE,
   HK_META_OBJECT_KEY_G17P_BLOCK_BLIT_IMAGE,
};

enum hk_meta_sparse_buffer_flags {
   HK_META_SPARSE_BUFFER_OOB = BITFIELD_BIT(0),
};

struct hk_meta_sparse_buffer_copy_key {
   enum hk_meta_object_key_type key_type;
   uint32_t chunk_size;
   uint32_t flags;
};
static_assert(sizeof(struct hk_meta_sparse_buffer_copy_key) == 12,
              "sparse buffer copy key must have no padding");

struct hk_meta_sparse_buffer_copy_info {
   uint64_t src_addr;
   uint64_t dst_addr;
   uint64_t map_addr;
   uint64_t resource_base;
   uint32_t size;
   uint32_t page_count;
   uint32_t start_page;
   uint32_t in_page_off;
};
static_assert(sizeof(struct hk_meta_sparse_buffer_copy_info) == 48,
              "sparse buffer copy push data must be tightly packed");

struct hk_meta_sparse_buffer_copy_window_info {
   uint64_t src_addr;
   uint64_t dst_addr;
   uint64_t word0_addr;
   uint32_t size;
   uint32_t in_page_off;
   uint32_t bit_off;
   uint32_t w1_shift;
   uint32_t req_mask;
   uint32_t pad;
};
static_assert(sizeof(struct hk_meta_sparse_buffer_copy_window_info) == 48,
              "windowed sparse buffer copy push data must be tightly packed");

static bool hk_xfer_overlap_begin(struct hk_cmd_buffer *cmd,
                                  const struct hk_xfer_range *range);
static void hk_xfer_overlap_end(struct hk_cmd_buffer *cmd,
                                bool was_meta_overlap);

struct hk_sparse_page_window {
   bool in_bounds;
   bool fits_window;
   uint64_t word0_addr;
   uint32_t first_page;
   uint32_t in_page_off;
   uint32_t bit_off;
   uint32_t w1_shift;
   uint32_t req_mask;
};

/* Compute record-time immutable page-window geometry for a sparse buffer range.
 * Only the residency bits inside sparse_map can change after recording via
 * vkQueueBindSparse; resource_base, page_count, and the word addresses are
 * fixed at buffer creation, so a <= 32-page span can be loaded live from
 * sparse_map once per dispatch in @preamble via at most two uint32_t words,
 * and larger in-bounds ranges can use 32-bit page indices without carry chains. */
static struct hk_sparse_page_window
hk_sparse_compute_window(const struct hk_buffer *buf, uint64_t addr,
                         uint64_t size)
{
   struct hk_sparse_page_window w = {0};
   if (!buf || !buf->sparse_map || !size || !buf->sparse_map_entries)
      return w;

   const uint64_t base = buf->va->addr;
   if (addr < base || size > UINT64_MAX - addr)
      return w;

   static_assert(AIL_PAGESIZE == (1u << 14), "update sparse window lookup");
   const uint64_t rel_start = addr - base;
   const uint64_t rel_last = rel_start + (size - 1);
   const uint64_t first_page = rel_start >> 14;
   const uint64_t last_page = rel_last >> 14;
   if (last_page >= buf->sparse_map_entries)
      return w;

   w.in_bounds = true;
   w.first_page = (uint32_t)first_page;
   w.in_page_off = (uint32_t)(rel_start & (AIL_PAGESIZE - 1));

   const uint64_t span = (last_page - first_page) + 1;
   if (span > 32)
      return w;

   const uint32_t word_idx = (uint32_t)(first_page >> 5);
   const uint32_t bit_off = (uint32_t)(first_page & 31);
   const bool needs_w1 = bit_off + (uint32_t)span > 32;

   w.fits_window = true;
   w.word0_addr = hk_buffer_sparse_map_addr(buf) +
                  sizeof(struct hk_sparse_buffer_map_header) +
                  (uint64_t)word_idx * sizeof(uint32_t);
   w.bit_off = bit_off;
   w.w1_shift = needs_w1 ? (32u - bit_off) : 0u;
   w.req_mask = span == 32 ? UINT32_MAX : ((1u << (uint32_t)span) - 1u);
   return w;
}

static nir_def *
hk_load_sparse_buffer_copy_info(nir_builder *b, unsigned bit_size,
                                size_t offset)
{
   return nir_load_push_constant(b, 1, bit_size, nir_imm_int(b, offset));
}

static void
hk_build_sparse_window_bits(nir_builder *b, nir_def *word0_addr,
                            nir_def *bit_off, nir_def *w1_shift,
                            nir_def *req_mask, nir_def **bits_out,
                            nir_def **all_out)
{
   /* Both word0_addr and word0_addr + w1_off are proven in-bounds of
    * sparse_map by hk_sparse_compute_window(), and all inputs are uniform push
    * constants so AGX hoists these live bitmap loads into @preamble (once per
    * dispatch). */
   nir_def *w0 = nir_load_global_constant(
      b, 1, 32, word0_addr, .align_mul = sizeof(uint32_t),
      .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                ACCESS_CAN_SPECULATE);
   nir_def *has_w1 = nir_ine_imm(b, w1_shift, 0);
   nir_def *w1_off = nir_bcsel(b, has_w1, nir_imm_int(b, sizeof(uint32_t)),
                               nir_imm_int(b, 0));
   nir_def *w1_addr = nir_iadd(b, word0_addr, nir_u2u64(b, w1_off));
   nir_def *w1 = nir_load_global_constant(
      b, 1, 32, w1_addr, .align_mul = sizeof(uint32_t),
      .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                ACCESS_CAN_SPECULATE);
   nir_def *lo = nir_ushr(b, w0, bit_off);
   nir_def *hi =
      nir_bcsel(b, has_w1, nir_ishl(b, w1, w1_shift), nir_imm_int(b, 0));
   nir_def *bits = nir_iand(b, nir_ior(b, lo, hi), req_mask);
   *bits_out = bits;
   *all_out = nir_ieq(b, bits, req_mask);
}

static nir_def *
hk_sparse_window_bit_test(nir_builder *b, nir_def *bits, nir_def *in_page_off,
                          nir_def *offset32)
{
   static_assert(AIL_PAGESIZE == (1u << 14), "update sparse copy lookup");
   nir_def *rel_page =
      nir_ushr_imm(b, nir_iadd(b, in_page_off, offset32), 14);
   /* Keep the bit test as a variable mask rather than (bits >> rel_page) & 1:
    * nir_opt_algebraic folds the latter into a 1-bit ubitfield_extract, whose
    * shift count is not masked to 5 bits in the AGX backend. */
   nir_def *mask = nir_ishl(b, nir_imm_int(b, 1), rel_page);
   return nir_ine_imm(b, nir_iand(b, bits, mask), 0);
}

static nir_def *
hk_build_sparse_page32_resident(nir_builder *b, nir_def *page32,
                                nir_def *map_addr)
{
   /* In-bounds 32-bit page lookup: folds directly into a single AGX3 indexed
    * device_load map_addr, word_idx, shift=2 with zero 64-bit carry chains. */
   nir_def *word_off = nir_ishl_imm(b, nir_ushr_imm(b, page32, 5), 2);
   nir_def *word_addr = nir_iadd(b, map_addr, nir_u2u64(b, word_off));
   nir_def *word = nir_load_global_constant(
      b, 1, 32, word_addr, .align_mul = sizeof(uint32_t),
      .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
   /* Keep the bit test as a variable mask rather than (word >> bit) & 1:
    * nir_opt_algebraic folds the latter into a 1-bit ubitfield_extract, whose
    * shift count is not masked to 5 bits in the AGX backend. */
   nir_def *bit = nir_iand_imm(b, page32, 31);
   nir_def *mask = nir_ishl(b, nir_imm_int(b, 1), bit);
   return nir_ine_imm(b, nir_iand(b, word, mask), 0);
}

static nir_def *
hk_build_sparse_page_idx_resident(nir_builder *b, nir_def *page,
                                  nir_def *map_addr, nir_def *page_count)
{
   nir_def *page_in_range = nir_ult(b, page, nir_u2u64(b, page_count));
   nir_def *page32 = nir_u2u32(b, page);
   nir_def *word_off = nir_ishl_imm(b, nir_ushr_imm(b, page32, 5), 2);
   nir_def *word_addr = nir_iadd(b, map_addr, nir_u2u64(b, word_off));
   nir_def *safe_word_addr = nir_bcsel(
      b, page_in_range, word_addr, nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS));
   nir_def *word = nir_load_global_constant(
      b, 1, 32, safe_word_addr, .align_mul = sizeof(uint32_t),
      .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
   nir_def *bit = nir_iand_imm(b, page32, 31);
   nir_def *mask = nir_ishl(b, nir_imm_int(b, 1), bit);
   return nir_iand(b, page_in_range,
                   nir_ine_imm(b, nir_iand(b, word, mask), 0));
}

struct hk_sparse_wg_residency {
   nir_def *p0;
   nir_def *r0;
   nir_def *r1;
   nir_def *all;
};

/* A single workgroup spans at most 1024 B (64 * 16 B <= AIL_PAGESIZE), so it
 * touches at most two consecutive 16 KiB pages (p0 and p1). Computing those
 * one or two workgroup-uniform live residency bits lets all threads in the
 * workgroup skip per-thread straddle checks when both pages are resident.
 * Both endpoints are proven in-bounds by the CPU. */
static struct hk_sparse_wg_residency
hk_build_sparse_wg_pages(nir_builder *b, nir_def *wg_first_addr,
                         nir_def *wg_last_addr, nir_def *map_addr,
                         nir_def *resource_base)
{
   static_assert(AIL_PAGESIZE == (1u << 14), "update sparse copy lookup");
   nir_def *p0 =
      nir_ushr_imm(b, nir_isub(b, wg_first_addr, resource_base), 14);
   nir_def *p1 =
      nir_ushr_imm(b, nir_isub(b, wg_last_addr, resource_base), 14);
   nir_def *r0 =
      hk_build_sparse_page32_resident(b, nir_u2u32(b, p0), map_addr);
   nir_if *nif = nir_push_if(b, nir_ine(b, p1, p0));
   nif->control = nir_selection_control_dont_flatten;
   nir_def *r1_other =
      hk_build_sparse_page32_resident(b, nir_u2u32(b, p1), map_addr);
   nir_pop_if(b, nif);
   nir_def *r1 = nir_if_phi(b, r1_other, r0);
   return (struct hk_sparse_wg_residency){
      .p0 = p0,
      .r0 = r0,
      .r1 = r1,
      .all = nir_iand(b, r0, r1),
   };
}

static nir_def *
hk_sparse_wg_addr_resident(nir_builder *b,
                           const struct hk_sparse_wg_residency *wg,
                           nir_def *access_addr, nir_def *resource_base)
{
   nir_def *page =
      nir_ushr_imm(b, nir_isub(b, access_addr, resource_base), 14);
   return nir_bcsel(b, nir_ieq(b, page, wg->p0), wg->r0, wg->r1);
}

static nir_shader *
build_sparse_buffer_copy_window_shader(
   const struct hk_device *dev,
   const struct hk_meta_sparse_buffer_copy_key *key)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "hk-meta-sparse-buffer-copy-window");

   b.shader->info.workgroup_size[0] =
      vk_meta_buffer_access_wg_size(&dev->meta, key->chunk_size);
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   assert(util_is_power_of_two_nonzero(key->chunk_size));
   uint32_t bit_size;
   uint32_t components;
   if (key->chunk_size <= 4) {
      bit_size = key->chunk_size * 8;
      components = 1;
   } else {
      bit_size = 32;
      components = key->chunk_size / 4;
   }
   assert(components < NIR_MAX_VEC_COMPONENTS);

   nir_def *word0_addr = hk_load_sparse_buffer_copy_info(
      &b, 64, offsetof(struct hk_meta_sparse_buffer_copy_window_info, word0_addr));
   nir_def *bit_off = hk_load_sparse_buffer_copy_info(
      &b, 32, offsetof(struct hk_meta_sparse_buffer_copy_window_info, bit_off));
   nir_def *w1_shift = hk_load_sparse_buffer_copy_info(
      &b, 32, offsetof(struct hk_meta_sparse_buffer_copy_window_info, w1_shift));
   nir_def *req_mask = hk_load_sparse_buffer_copy_info(
      &b, 32, offsetof(struct hk_meta_sparse_buffer_copy_window_info, req_mask));
   nir_def *src_bits, *src_all;
   hk_build_sparse_window_bits(&b, word0_addr, bit_off, w1_shift, req_mask,
                               &src_bits, &src_all);

   nir_def *global_id = nir_load_global_invocation_id(&b, 32);
   nir_def *offset32 =
      nir_imul_imm(&b, nir_channel(&b, global_id, 0), key->chunk_size);
   nir_def *size = hk_load_sparse_buffer_copy_info(
      &b, 32, offsetof(struct hk_meta_sparse_buffer_copy_window_info, size));

   nir_push_if(&b, nir_ult(&b, offset32, size));
   {
      nir_def *offset = nir_u2u64(&b, offset32);
      nir_def *src_addr = hk_load_sparse_buffer_copy_info(
         &b, 64,
         offsetof(struct hk_meta_sparse_buffer_copy_window_info, src_addr));
      nir_def *dst_addr = hk_load_sparse_buffer_copy_info(
         &b, 64,
         offsetof(struct hk_meta_sparse_buffer_copy_window_info, dst_addr));
      nir_def *src_access_addr = nir_iadd(&b, src_addr, offset);
      nir_def *dst_access_addr = nir_iadd(&b, dst_addr, offset);

      nir_if *fast_if = nir_push_if(&b, src_all);
      fast_if->control = nir_selection_control_dont_flatten;
      {
         nir_def *data = nir_load_global(&b, components, bit_size,
                                         src_access_addr,
                                         .align_mul = bit_size / 8);
         nir_store_global(&b, data, dst_access_addr,
                          .align_mul = key->chunk_size);
      }
      nir_push_else(&b, fast_if);
      {
         nir_def *in_page_off = hk_load_sparse_buffer_copy_info(
            &b, 32,
            offsetof(struct hk_meta_sparse_buffer_copy_window_info,
                     in_page_off));
         nir_def *src_res =
            hk_sparse_window_bit_test(&b, src_bits, in_page_off, offset32);
         nir_def *load_addr = nir_bcsel(
            &b, src_res, src_access_addr,
            nir_imm_int64(&b, AGX_ZERO_PAGE_ADDRESS));
         nir_def *data = nir_load_global(&b, components, bit_size, load_addr,
                                         .align_mul = bit_size / 8);
         nir_store_global(&b, data, dst_access_addr,
                          .align_mul = key->chunk_size);
      }
      nir_pop_if(&b, fast_if);
   }
   nir_pop_if(&b, NULL);

   return b.shader;
}

static nir_shader *
build_sparse_buffer_copy_shader(const struct hk_device *dev,
                                const struct hk_meta_sparse_buffer_copy_key *key)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "hk-meta-sparse-buffer-copy");

   b.shader->info.workgroup_size[0] =
      vk_meta_buffer_access_wg_size(&dev->meta, key->chunk_size);
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   assert(util_is_power_of_two_nonzero(key->chunk_size));
   uint32_t bit_size;
   uint32_t components;
   if (key->chunk_size <= 4) {
      bit_size = key->chunk_size * 8;
      components = 1;
   } else {
      bit_size = 32;
      components = key->chunk_size / 4;
   }
   assert(components < NIR_MAX_VEC_COMPONENTS);

   const bool oob_check = key->flags & HK_META_SPARSE_BUFFER_OOB;

   nir_def *global_id = nir_load_global_invocation_id(&b, 32);
   nir_def *offset32 =
      nir_imul_imm(&b, nir_channel(&b, global_id, 0), key->chunk_size);
   nir_def *size = hk_load_sparse_buffer_copy_info(
      &b, 32, offsetof(struct hk_meta_sparse_buffer_copy_info, size));

   nir_push_if(&b, nir_ult(&b, offset32, size));
   {
      nir_def *offset = nir_u2u64(&b, offset32);
      /* Clamp offset32 to [0, size - 1] for in-bounds bitmap indexing so
       * inactive tail threads cannot speculate a word past sparse_map if the
       * compiler hoists the constant bitmap load above the bounds check. */
      nir_def *clamped_off =
         !oob_check ? nir_umin(&b, offset32, nir_iadd_imm(&b, size, -1)) : NULL;
      nir_def *src_addr = hk_load_sparse_buffer_copy_info(
         &b, 64, offsetof(struct hk_meta_sparse_buffer_copy_info, src_addr));
      nir_def *dst_addr = hk_load_sparse_buffer_copy_info(
         &b, 64, offsetof(struct hk_meta_sparse_buffer_copy_info, dst_addr));
      nir_def *map_addr = hk_load_sparse_buffer_copy_info(
         &b, 64, offsetof(struct hk_meta_sparse_buffer_copy_info, map_addr));

      nir_def *src_access_addr = nir_iadd(&b, src_addr, offset);
      nir_def *src_resident;
      if (!oob_check) {
         nir_def *start_page = hk_load_sparse_buffer_copy_info(
            &b, 32,
            offsetof(struct hk_meta_sparse_buffer_copy_info, start_page));
         nir_def *in_page_off = hk_load_sparse_buffer_copy_info(
            &b, 32,
            offsetof(struct hk_meta_sparse_buffer_copy_info, in_page_off));
         nir_def *src_page32 = nir_iadd(
            &b, start_page,
            nir_ushr_imm(&b, nir_iadd(&b, in_page_off, clamped_off), 14));
         src_resident =
            hk_build_sparse_page32_resident(&b, src_page32, map_addr);
      } else {
         nir_def *resource_base = hk_load_sparse_buffer_copy_info(
            &b, 64,
            offsetof(struct hk_meta_sparse_buffer_copy_info, resource_base));
         nir_def *page_count = hk_load_sparse_buffer_copy_info(
            &b, 32,
            offsetof(struct hk_meta_sparse_buffer_copy_info, page_count));
         nir_def *src_page =
            nir_ushr_imm(&b, nir_isub(&b, src_access_addr, resource_base), 14);
         src_resident = hk_build_sparse_page_idx_resident(
            &b, src_page, map_addr, page_count);
      }

      nir_def *load_addr = nir_bcsel(&b, src_resident, src_access_addr,
                                     nir_imm_int64(&b, AGX_ZERO_PAGE_ADDRESS));
      nir_def *data = nir_load_global(&b, components, bit_size, load_addr,
                                      .align_mul = bit_size / 8);
      nir_store_global(&b, data, nir_iadd(&b, dst_addr, offset),
                       .align_mul = key->chunk_size);
   }
   nir_pop_if(&b, NULL);

   return b.shader;
}

static VkResult
get_sparse_buffer_copy_pipeline(struct hk_device *dev,
                                const struct hk_meta_sparse_buffer_copy_key *key,
                                VkPipelineLayout *layout_out,
                                VkPipeline *pipeline_out)
{
   const bool windowed =
      key->key_type == HK_META_OBJECT_KEY_SPARSE_BUFFER_COPY_WINDOW;
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0,
      .size = windowed ? sizeof(struct hk_meta_sparse_buffer_copy_window_info)
                       : sizeof(struct hk_meta_sparse_buffer_copy_info),
   };
   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, NULL, &push_range, key, sizeof(*key), layout_out);
   if (unlikely(result != VK_SUCCESS))
      return result;

   VkPipeline cached =
      vk_meta_lookup_pipeline(&dev->meta, key, sizeof(*key));
   if (cached != VK_NULL_HANDLE) {
      *pipeline_out = cached;
      return VK_SUCCESS;
   }

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = windowed ? build_sparse_buffer_copy_window_shader(dev, key)
                      : build_sparse_buffer_copy_shader(dev, key),
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_info,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *layout_out,
   };

   result = vk_meta_create_compute_pipeline(
      &dev->vk, &dev->meta, &info, key, sizeof(*key), pipeline_out);
   ralloc_free(nir_info.nir);
   return result;
}

static void
hk_g17p_sparse_buffer_copy(struct hk_cmd_buffer *cmd,
                           struct hk_buffer *src_buffer, uint64_t src_addr,
                           uint64_t dst_addr, VkDeviceSize size, bool overlap)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   assert(agx_chip_agx3_path(dev->dev.chip) && src_buffer->sparse_map);

   if (!size)
      return;

   /* Resident reads use the primary VA and nonresident reads substitute the
    * fixed zero page. Read the live map on the GPU (once per dispatch in
    * @preamble for <= 32-page windows on preamble-capable chips, or per thread
    * via in-bounds 32-bit indexed lookup for larger copies) so a sparse bind
    * submitted after command-buffer recording still affects this copy. */
   uint64_t align = src_addr | dst_addr | size;
   assert(align != 0);
   const uint32_t chunk_size = 1u << MIN2(4, ffsll(align) - 1);

   const struct vk_physical_device *pdev = dev->vk.physical;
   const uint32_t workgroup_size =
      vk_meta_buffer_access_wg_size(&dev->meta, chunk_size);
   const uint32_t bytes_per_workgroup = workgroup_size * chunk_size;
   const uint32_t max_dispatch_size = (uint32_t)MIN2(
      (uint64_t)pdev->properties.maxComputeWorkGroupCount[0] *
         bytes_per_workgroup,
      (uint64_t)(1u << 30));

   const struct hk_sparse_page_window src_win =
      hk_sparse_compute_window(src_buffer, src_addr, size);
   const bool use_window = hk_compute_preamble_enabled(&dev->dev) &&
                           size <= max_dispatch_size && src_win.fits_window;

   const struct hk_meta_sparse_buffer_copy_key key = {
      .key_type = use_window ? HK_META_OBJECT_KEY_SPARSE_BUFFER_COPY_WINDOW
                             : HK_META_OBJECT_KEY_SPARSE_BUFFER_COPY,
      .chunk_size = chunk_size,
      .flags = !use_window && !src_win.in_bounds ? HK_META_SPARSE_BUFFER_OOB
                                                 : 0,
   };
   VkPipelineLayout layout;
   VkPipeline pipeline;
   VkResult result =
      get_sparse_buffer_copy_pipeline(dev, &key, &layout, &pipeline);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkCommandBuffer command_buffer = vk_command_buffer_to_handle(&cmd->vk);

   disp->CmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                         pipeline);

   const bool track_overlap =
      overlap && size <= UINT64_MAX - src_addr && size <= UINT64_MAX - dst_addr;
   const bool was_global_store = cmd->state.xfer_global_store_recording;
   bool was_overlap = false;
   if (track_overlap) {
      was_overlap = hk_xfer_overlap_begin(
         cmd, &(struct hk_xfer_range){src_addr, src_addr + size, dst_addr,
                                      dst_addr + size});
   }
   cmd->state.xfer_global_store_recording = true;

   if (use_window) {
      const struct hk_meta_sparse_buffer_copy_window_info args = {
         .src_addr = src_addr,
         .dst_addr = dst_addr,
         .word0_addr = src_win.word0_addr,
         .size = (uint32_t)size,
         .in_page_off = src_win.in_page_off,
         .bit_off = src_win.bit_off,
         .w1_shift = src_win.w1_shift,
         .req_mask = src_win.req_mask,
      };
      const uint32_t workgroups = DIV_ROUND_UP(args.size, bytes_per_workgroup);

      disp->CmdPushConstants(command_buffer, layout,
                             VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(args),
                             &args);
      disp->CmdDispatch(command_buffer, workgroups, 1, 1);
   } else {
      while (size) {
         const uint32_t chunk = (uint32_t)MIN2(size, max_dispatch_size);
         const uint64_t src_rel =
            src_win.in_bounds ? (src_addr - src_buffer->va->addr) : 0;
         const struct hk_meta_sparse_buffer_copy_info args = {
            .src_addr = src_addr,
            .dst_addr = dst_addr,
            .map_addr = hk_buffer_sparse_map_addr(src_buffer) +
                        sizeof(struct hk_sparse_buffer_map_header),
            .resource_base = src_buffer->va->addr,
            .size = chunk,
            .page_count = src_buffer->sparse_map_entries,
            .start_page = (uint32_t)(src_rel >> 14),
            .in_page_off = (uint32_t)(src_rel & (AIL_PAGESIZE - 1)),
         };
         const uint32_t workgroups =
            DIV_ROUND_UP(args.size, bytes_per_workgroup);

         disp->CmdPushConstants(command_buffer, layout,
                                VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(args),
                                &args);
         disp->CmdDispatch(command_buffer, workgroups, 1, 1);

         src_addr += args.size;
         dst_addr += args.size;
         size -= args.size;
      }
   }

   cmd->state.xfer_global_store_recording = was_global_store;
   if (track_overlap)
      hk_xfer_overlap_end(cmd, was_overlap);
}

static void
hk_g17p_sparse_buffer_copy_region(struct hk_cmd_buffer *cmd,
                                  struct hk_buffer *src_buffer,
                                  uint64_t src_addr, uint64_t dst_addr,
                                  VkDeviceSize size, bool overlap)
{
   if (size > 16 && ((src_addr | dst_addr) & 15) == 0 && (size & 15) != 0) {
      const VkDeviceSize tail = size & 15;
      const VkDeviceSize bulk = size - tail;
      hk_g17p_sparse_buffer_copy(cmd, src_buffer, src_addr, dst_addr, bulk,
                                 overlap);
      hk_g17p_sparse_buffer_copy(cmd, src_buffer, src_addr + bulk,
                                 dst_addr + bulk, tail, overlap);
   } else {
      hk_g17p_sparse_buffer_copy(cmd, src_buffer, src_addr, dst_addr, size,
                                 overlap);
   }
}

#define BINDING_OUTPUT 0
#define BINDING_INPUT  1

static VkFormat
aspect_format(VkFormat fmt, VkImageAspectFlags aspect)
{
   bool depth = (aspect & VK_IMAGE_ASPECT_DEPTH_BIT);
   bool stencil = (aspect & VK_IMAGE_ASPECT_STENCIL_BIT);

   assert(!(depth && stencil));

   switch (fmt) {
   case VK_FORMAT_D32_SFLOAT:
      return VK_FORMAT_R32_SFLOAT;
   case VK_FORMAT_D32_SFLOAT_S8_UINT:
      return stencil ? VK_FORMAT_R8_UINT : VK_FORMAT_R32_SFLOAT;
   case VK_FORMAT_D16_UNORM:
      return VK_FORMAT_R16_UNORM;
   case VK_FORMAT_S8_UINT:
      return VK_FORMAT_R8_UINT;
   case VK_FORMAT_D16_UNORM_S8_UINT:
      return stencil ? VK_FORMAT_R8_UINT : VK_FORMAT_R16_UNORM;
   default:
      break;
   }

   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(fmt);

   /* A single-plane YCbCr format -- the interleaved 4:2:2 families -- is still
    * a YCbCr format, but its one plane is addressed by COLOR, not PLANE_0, so
    * it has no plane aspect to translate. Answer with the format itself.
    * Falling into the switch reached UNREACHABLE(), which a release build
    * compiles to __builtin_unreachable(): the caller then continued on an
    * undefined VkFormat rather than trapping. */
   if (ycbcr_info && ycbcr_info->n_planes > 1) {
      switch (aspect) {
      case VK_IMAGE_ASPECT_PLANE_0_BIT:
         return ycbcr_info->planes[0].format;
      case VK_IMAGE_ASPECT_PLANE_1_BIT:
         return ycbcr_info->planes[1].format;
      case VK_IMAGE_ASPECT_PLANE_2_BIT:
         return ycbcr_info->planes[2].format;
      default:
         UNREACHABLE("invalid ycbcr aspect");
      }
   }

   return fmt;
}

/*
 * Canonicalize formats to simplify the copies. The returned format must in the
 * same compression class, and should roundtrip lossless (minifloat formats are
 * the unfortunate exception).
 */
enum pipe_format
hk_canonical_copy_format_pipe(enum pipe_format fmt)
{
   /* Single-plane packed 4:2:2 formats are 2x1-blocked without an AIL pixel
    * format entry. Map each 4- or 8-byte block to a raw integer word format
    * so AGX2 compute meta-copies address blocks through view_denominator(). */
   if (util_format_description(fmt)->layout == UTIL_FORMAT_LAYOUT_SUBSAMPLED) {
      unsigned size_B = util_format_get_blocksize(fmt);
      assert(size_B == 4 || size_B == 8);

      return size_B == 8 ? PIPE_FORMAT_R32G32_UINT : PIPE_FORMAT_R32_UINT;
   }

   assert(ail_is_valid_pixel_format(fmt));

   if (util_format_is_compressed(fmt)) {
      unsigned size_B = util_format_get_blocksize(fmt);
      assert(size_B == 8 || size_B == 16);

      return size_B == 16 ? PIPE_FORMAT_R32G32B32A32_UINT
                          : PIPE_FORMAT_R32G32_UINT;
   }

#define CASE(x, y) [AGX_CHANNELS_##x] = PIPE_FORMAT_##y
   /* clang-format off */
   static enum pipe_format map[] = {
      CASE(R8,           R8_UINT),
      CASE(R16,          R16_UNORM /* XXX: Hack for Z16 copies */),
      CASE(R8G8,         R8G8_UINT),
      CASE(R5G6B5,       R5G6B5_UNORM),
      CASE(R4G4B4A4,     R4G4B4A4_UNORM),
      CASE(A1R5G5B5,     A1R5G5B5_UNORM),
      CASE(R5G5B5A1,     B5G5R5A1_UNORM),
      CASE(R32,          R32_UINT),
      CASE(R16G16,       R16G16_UINT),
      CASE(R11G11B10,    R11G11B10_FLOAT),
      CASE(R10G10B10A2,  R10G10B10A2_UNORM),
      CASE(R9G9B9E5,     R9G9B9E5_FLOAT),
      CASE(R8G8B8A8,     R8G8B8A8_UINT),
      CASE(R32G32,       R32G32_UINT),
      CASE(R16G16B16A16, R16G16B16A16_UINT),
      CASE(R32G32B32A32, R32G32B32A32_UINT),
   };
   /* clang-format on */
#undef CASE

   enum agx_channels channels = ail_pixel_format[fmt].channels;
   assert(channels < ARRAY_SIZE(map) && "all valid channels handled");
   assert(map[channels] != PIPE_FORMAT_NONE && "all valid channels handled");
   return map[channels];
}

static enum pipe_format
canonical_format_pipe(enum pipe_format fmt)
{
   return hk_canonical_copy_format_pipe(fmt);
}

/* An uncompressed view of a blocked image has its extent divided by the block
 * (hk_image_view.c:view_denominator), and that path addresses one layer of one
 * level at a time.  Copies of such an image therefore have to be issued layer
 * by layer.  Block-compressed formats are the familiar case; the single-plane
 * 4:2:2 formats are 2x1-blocked without being compressed, so test the block
 * rather than util_format_is_compressed().
 */
static bool
hk_copy_format_is_blocked(VkFormat fmt)
{
   const enum pipe_format p = hk_format_to_pipe_format(fmt);
   return util_format_get_blockwidth(p) > 1 ||
          util_format_get_blockheight(p) > 1 ||
          util_format_get_blockdepth(p) > 1;
}

static VkFormat
canonical_format(VkFormat fmt)
{
   return vk_format_from_pipe_format(
      canonical_format_pipe(hk_format_to_pipe_format(fmt)));
}

static inline VkFormat hk_meta_bitwise_copy_format(VkFormat format);
static VkFormat hk_meta_compressed_copy_format(VkFormat fmt);

static VkFormat
hk_meta_compute_copy_format(struct vk_device *device, VkFormat format,
                            bool compressed)
{
   const struct hk_device *dev = container_of(device, struct hk_device, vk);
   if (hk_agx2_packed_float_copy(dev->dev.chip, format))
      return compressed ? hk_meta_compressed_copy_format(format)
                        : VK_FORMAT_R32_UINT;
   return canonical_format(format);
}

/*
 * Copy view for a losslessly compressed G17P colour plane.
 *
 * Compressed data is only decodable through a view of the same compression
 * (channel) class: ail_formats_compatible(). G17P's usual packed-word aliases
 * (R32_UINT for any 4-byte format, R16_UINT for any 2-byte format, ...) are
 * not: an RGBA8 image written through an R32_UINT PBE is compressed as one
 * 32-bit channel and decodes as garbage through the application's RGBA8
 * view, and vice versa (magenta sampled sources, white readbacks of
 * normalized stores).
 *
 * Use the canonical view of the image's own channel class, and prefer its
 * integer member where one exists so the copy stays bitwise: R16 and
 * R10G10B10A2 canonicalize to UNORM for AGX2's Z16 copies, but their UINT
 * members are in the same class.
 */
static VkFormat
hk_meta_compressed_copy_format(VkFormat fmt)
{
   const enum pipe_format p_format = hk_format_to_pipe_format(fmt);
   enum pipe_format view = canonical_format_pipe(p_format);

   if (view == PIPE_FORMAT_R16_UNORM)
      view = PIPE_FORMAT_R16_UINT;
   else if (view == PIPE_FORMAT_R10G10B10A2_UNORM)
      view = PIPE_FORMAT_R10G10B10A2_UINT;

   assert(ail_formats_compatible(p_format, view));
   return vk_format_from_pipe_format(view);
}

enum copy_type {
   BUF2IMG,
   IMG2BUF,
   IMG2IMG,
};

struct vk_meta_push_data {
   uint64_t buffer;

   uint32_t row_extent;
   uint32_t slice_or_layer_extent;

   int32_t src_offset_el[4];
   int32_t dst_offset_el[4];
   uint32_t grid_el[3];
} PACKED;

#define get_push(b, name)                                                      \
   nir_load_push_constant(                                                     \
      b, 1, sizeof(((struct vk_meta_push_data *)0)->name) * 8,                 \
      nir_imm_int(b, offsetof(struct vk_meta_push_data, name)))

struct vk_meta_image_copy_key {
   enum vk_meta_object_key_type key_type;
   enum copy_type type;
   enum pipe_format src_format, dst_format;
   unsigned block_size;
   unsigned nr_samples;
   bool block_based;
};

/* Texels each thread of an image-to-buffer copy moves. At one 4-byte texel a
 * thread the copy costs per thread, not per byte (1280x720 RGBA8 on G17P:
 * 72 us; the same bytes as 16-byte texels: 25 us). A thread takes texels a
 * tile width apart, so each store of a SIMD group stays one contiguous run.
 */
static unsigned
copy_texels_per_thread(const struct vk_meta_image_copy_key *key)
{
   return key->type == IMG2BUF && key->block_size <= 4 &&
                key->nr_samples == 1 && !key->block_based
             ? 4
             : 1;
}

static nir_def *
linearize_coords(nir_builder *b, nir_def *coord,
                 const struct vk_meta_image_copy_key *key)
{
   assert(key->nr_samples == 1 && "buffer<-->image copies not multisampled");

   nir_def *row_extent = get_push(b, row_extent);
   nir_def *slice_or_layer_extent = get_push(b, slice_or_layer_extent);
   nir_def *x = nir_channel(b, coord, 0);
   nir_def *y = nir_channel(b, coord, 1);
   nir_def *z_or_layer = nir_channel(b, coord, 2);

   nir_def *v = nir_imul_imm(b, x, key->block_size);

   v = nir_iadd(b, v, nir_imul(b, y, row_extent));
   v = nir_iadd(b, v, nir_imul(b, z_or_layer, slice_or_layer_extent));

   return nir_udiv_imm(b, v, key->block_size);
}

static bool
is_format_native(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R8_UINT:
   case PIPE_FORMAT_R8G8_UINT:
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32G32_UINT:
   case PIPE_FORMAT_R16G16_UINT:
   case PIPE_FORMAT_R16_UNORM:
      /* TODO: debug me .. why do these fail */
      return false;
   case PIPE_FORMAT_R11G11B10_FLOAT:
   case PIPE_FORMAT_R9G9B9E5_FLOAT:
   case PIPE_FORMAT_R16G16B16A16_UINT:
   case PIPE_FORMAT_R32G32B32A32_UINT:
   case PIPE_FORMAT_R8G8B8A8_UINT:
   case PIPE_FORMAT_R10G10B10A2_UNORM:
      return true;
   case PIPE_FORMAT_R5G6B5_UNORM:
   case PIPE_FORMAT_R4G4B4A4_UNORM:
   case PIPE_FORMAT_A1R5G5B5_UNORM:
   case PIPE_FORMAT_B5G5R5A1_UNORM:
      return false;
   default:
      UNREACHABLE("expected canonical");
   }
}

/* nir_format_pack_rgba(), except that R11G11B10 keeps NaN. A compressed
 * R11G11B10 image is copied through its own class (an R32_UINT view cannot
 * decode it), so its texels pass through float, and the texture unit returns
 * a NaN field as NaN. nir_format_pack_11f11f10f() clamps with fmax(), which
 * turns NaN into zero, and a float compare-and-select clamp did not keep it
 * either, so the fields are fixed up from the texels' own bits with integer
 * compares: NaN stays NaN, a negative value becomes zero, and every other
 * value converts through float16 exactly (an 11- or 10-bit float is a
 * float16 with the sign and low mantissa bits dropped). */
static nir_def *
hk_pack_rgba(nir_builder *b, enum pipe_format format, nir_def *color)
{
   if (format != PIPE_FORMAT_R11G11B10_FLOAT)
      return nir_format_pack_rgba(b, format, color);

   nir_def *packed = nir_imm_int(b, 0);
   for (unsigned c = 0; c < 3; ++c) {
      const unsigned drop = c == 2 ? 5 : 4, mask = c == 2 ? 0x3ff : 0x7ff;
      nir_def *bits = nir_channel(b, color, c);
      nir_def *nan = nir_ult(b, nir_imm_int(b, 0x7f800000),
                             nir_iand_imm(b, bits, 0x7fffffff));
      nir_def *negative = nir_ilt(b, bits, nir_imm_int(b, 0));
      nir_def *field = nir_iand_imm(
         b, nir_ushr_imm(b, nir_u2u32(b, nir_f2f16(b, bits)), drop), mask);
      field = nir_bcsel(b, negative, nir_imm_int(b, 0), field);
      nir_def *mant = nir_iand_imm(b, nir_ushr_imm(b, bits, c == 2 ? 18 : 17),
                                   c == 2 ? 0x1f : 0x3f);
      mant = nir_bcsel(b, nir_ieq_imm(b, mant, 0),
                       nir_imm_int(b, c == 2 ? 0x10 : 0x20), mant);
      nir_def *nan_field = nir_ior_imm(b, mant, c == 2 ? 0x3e0 : 0x7c0);
      field = nir_bcsel(b, nan, nan_field, field);
      packed = nir_ior(b, packed, nir_ishl_imm(b, field, 11 * c));
   }
   return packed;
}

static nir_def *
load_store_formatted(nir_builder *b, nir_def *base, nir_def *index,
                     nir_def *value, enum pipe_format format, bool native_formatted_memory)
{
   if (util_format_is_depth_or_stencil(format))
      format = canonical_format_pipe(format);

   /* G17P now lowers this formatted intrinsic to a native packed
    * conversion plus one raw32-bit transfer. Keep the original compatible
    * compression-class view, without scalar normalize/shift/or expansion. */
   /* R11G11B10 always takes the software conversion, which keeps NaN. */
   if ((native_formatted_memory && is_format_native(format) &&
        format != PIPE_FORMAT_R11G11B10_FLOAT) ||
       (!native_formatted_memory && format == PIPE_FORMAT_R10G10B10A2_UNORM)) {
      enum pipe_format isa = ail_pixel_format[format].renderable;
      unsigned isa_size = util_format_get_blocksize(isa);
      unsigned isa_components = util_format_get_blocksize(format) / isa_size;
      unsigned shift = util_logbase2(isa_components);

      if (value) {
         nir_store_agx(b, value, base, index, .format = isa, .base = shift);
      } else {
         return nir_load_agx(b, 4, 32, base, index, .format = isa,
                             .base = shift);
      }
   } else {
      unsigned blocksize_B = util_format_get_blocksize(format);
      nir_def *addr =
         nir_iadd(b, base, nir_imul_imm(b, nir_u2u64(b, index), blocksize_B));

      if (value) {
         /* UINT texel fetch (or the format conversion above) already
          * guarantees each RGBA8 component fits eight bits. Pack without
          * redundant clamps, retaining one aligned 32-bit global store. */
         const unsigned rgba8_bits[] = {8, 8, 8, 8};
         nir_def *raw = !native_formatted_memory &&
                       format == PIPE_FORMAT_R8G8B8A8_UINT
            ? nir_format_pack_uint_unmasked(b, value, rgba8_bits, 4)
            : hk_pack_rgba(b, format, value);

         if (blocksize_B <= 4) {
            assert(raw->num_components == 1);
            raw = nir_u2uN(b, raw, blocksize_B * 8);
         } else {
            assert(raw->bit_size == 32);
            raw = nir_trim_vector(b, raw, blocksize_B / 4);
         }

         nir_store_global(b, raw, addr, .align_mul = blocksize_B);
      } else {
         nir_def *raw = nir_load_global(b, DIV_ROUND_UP(blocksize_B, 4),
                                        MIN2(32, blocksize_B * 8), addr,
                                        .align_mul = blocksize_B);

         return nir_format_unpack_rgba(b, raw, format);
      }
   }

   return NULL;
}

static nir_shader *
build_image_copy_shader(const struct vk_meta_image_copy_key *key,
                        bool native_formatted_memory, bool g18g)
{
   nir_builder build =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "hk-meta-copy");

   nir_builder *b = &build;
   b->shader->info.workgroup_size[0] = TILE_WIDTH;
   b->shader->info.workgroup_size[1] = TILE_HEIGHT;

   bool src_is_buf = key->type == BUF2IMG;
   bool dst_is_buf = key->type == IMG2BUF;

   bool msaa = key->nr_samples > 1;
   enum glsl_sampler_dim dim_2d =
      msaa ? GLSL_SAMPLER_DIM_MS : GLSL_SAMPLER_DIM_2D;
   enum glsl_sampler_dim dim_src = src_is_buf ? GLSL_SAMPLER_DIM_BUF : dim_2d;
   enum glsl_sampler_dim dim_dst = dst_is_buf ? GLSL_SAMPLER_DIM_BUF : dim_2d;

   const struct glsl_type *texture_type =
      glsl_sampler_type(dim_src, false, !src_is_buf, GLSL_TYPE_UINT);

   const struct glsl_type *image_type =
      glsl_image_type(dim_dst, !dst_is_buf, GLSL_TYPE_UINT);

   nir_variable *texture =
      nir_variable_create(b->shader, nir_var_uniform, texture_type, "source");
   nir_variable *image =
      nir_variable_create(b->shader, nir_var_image, image_type, "dest");

   image->data.descriptor_set = 0;
   image->data.binding = BINDING_OUTPUT;
   /* Partial tile copies read the destination before preserving its pixels.
    * The block-based variant issues a nir_image_deref_load on the destination,
    * so leave it readable; the non-block-based variant only writes to it. */
   image->data.access = key->block_based ? 0 : ACCESS_NON_READABLE;

   /* Multisampled stores use a linear PBE view. AGX2's address lowering
    * needs the texel size to convert the byte layer stride to samples.
    * Leaving the format unspecified makes that division use a zero texel
    * size, corrupting copies spanning multiple array layers. */
   if (msaa)
      image->data.image.format = key->dst_format;

   texture->data.descriptor_set = 0;
   texture->data.binding = BINDING_INPUT;

   /* Grab the offset vectors */
   nir_def *src_offset_el = nir_load_push_constant(
      b, 3, 32,
      nir_imm_int(b, offsetof(struct vk_meta_push_data, src_offset_el)));

   nir_def *dst_offset_el = nir_load_push_constant(
      b, 3, 32,
      nir_imm_int(b, offsetof(struct vk_meta_push_data, dst_offset_el)));

   nir_def *grid_2d_el = nir_load_push_constant(
      b, 2, 32, nir_imm_int(b, offsetof(struct vk_meta_push_data, grid_el)));

   /* We're done setting up variables, do the copy */
   unsigned tpt = copy_texels_per_thread(key);
   nir_def *coord0 = nir_load_global_invocation_id(b, 32);
   if (tpt > 1) {
      /* A group covers tpt tiles along x: wg.x * TILE_WIDTH * tpt + lid.x */
      nir_def *x = nir_channel(b, coord0, 0);
      nir_def *lx = nir_channel(b, nir_load_local_invocation_id(b), 0);
      x = nir_iadd(b, nir_imul_imm(b, nir_isub(b, x, lx), tpt), lx);
      coord0 = nir_vector_insert_imm(b, coord0, x, 0);
   }

   /* The destination format is already canonical, convert to an ISA format */
   enum pipe_format isa_format = PIPE_FORMAT_NONE;
   if (key->block_based) {
      enum pipe_format pipe = canonical_format_pipe(key->dst_format);
      isa_format = ail_pixel_format[pipe].renderable;
      assert(isa_format != PIPE_FORMAT_NONE);
   }

   nir_def *local_offset = nir_imm_int(b, 0);
   nir_def *lid = nir_trim_vector(b, nir_load_local_invocation_id(b), 2);
   lid = nir_u2u16(b, lid);

   nir_def *image_deref = &nir_build_deref_var(b, image)->def;
   nir_def *dst_coord = NULL;

   for (unsigned t = 0; t < tpt; ++t) {
      nir_def *coord =
         t ? nir_iadd(b, coord0, nir_imm_ivec3(b, TILE_WIDTH * t, 0, 0))
           : coord0;
      nir_def *src_coord =
         src_is_buf ? coord : nir_iadd(b, coord, src_offset_el);
      dst_coord = dst_is_buf ? coord : nir_iadd(b, coord, dst_offset_el);

      nir_def *coord_2d_el = nir_trim_vector(b, coord, 2);
      nir_def *in_bounds;
      if (key->block_based) {
         nir_def *offset_in_block_el =
            nir_umod_imm(b, nir_trim_vector(b, dst_offset_el, 2), TILE_WIDTH);

         dst_coord =
            nir_vector_insert_imm(b, nir_isub(b, dst_coord, offset_in_block_el),
                                  nir_channel(b, dst_coord, 2), 2);

         src_coord =
            nir_vector_insert_imm(b, nir_isub(b, src_coord, offset_in_block_el),
                                  nir_channel(b, src_coord, 2), 2);

         in_bounds = nir_uge(b, coord_2d_el, offset_in_block_el);
         in_bounds = nir_iand(
            b, in_bounds,
            nir_ult(b, coord_2d_el, nir_iadd(b, offset_in_block_el, grid_2d_el)));
      } else {
         in_bounds = nir_ult(b, coord_2d_el, grid_2d_el);
      }

      /* Special case handle buffer indexing */
      if (dst_is_buf) {
         assert(!key->block_based);
         dst_coord = linearize_coords(b, dst_coord, key);
      } else if (src_is_buf) {
         src_coord = linearize_coords(b, src_coord, key);
      }

      for (unsigned s = 0; s < key->nr_samples; ++s) {
         nir_def *ms_index = nir_imm_int(b, s);
         nir_def *value1 = NULL, *value2 = NULL;

         nir_push_if(b, nir_ball(b, in_bounds));
         {
            /* Copy formatted texel from texture to storage image */
            nir_deref_instr *deref = nir_build_deref_var(b, texture);

            if (src_is_buf) {
               value1 = load_store_formatted(b, get_push(b, buffer), src_coord,
                                             NULL, key->dst_format, native_formatted_memory);
            } else {
               value1 = nir_txf(b, src_coord, .texture_deref = deref,
                                .ms_index = msaa ? ms_index : NULL);
               nir_def_as_tex(value1)->backend_flags = AGX_TEXTURE_FLAG_NO_CLAMP;

               /* Munge according to the implicit conversions so we get a bit copy */
               if (key->src_format != key->dst_format) {
                  nir_def *packed =
                     hk_pack_rgba(b, key->src_format, value1);

                  value1 = nir_format_unpack_rgba(b, packed, key->dst_format);
               }
            }

            if (dst_is_buf) {
               load_store_formatted(b, get_push(b, buffer), dst_coord, value1,
                                    key->dst_format, native_formatted_memory);
            } else if (!key->block_based) {
               nir_image_deref_store(b, image_deref, nir_pad_vec4(b, dst_coord),
                                     ms_index, value1, nir_imm_int(b, 0),
                                     .image_dim = dim_dst,
                                     .image_array = !dst_is_buf,
                                     /* G18G derives the imgwci format from the
                                      * stored type; this kernel always writes
                                      * the canonical 4x32 uint texel. */
                                     .src_type = g18g ? nir_type_uint
                                                      : nir_type_invalid);
            }
         }
         nir_push_else(b, NULL);
         if (key->block_based) {
            /* Copy back the existing destination content */
            value2 = nir_image_deref_load(b, 4, 32, image_deref,
                                          nir_pad_vec4(b, dst_coord), ms_index,
                                          nir_imm_int(b, 0), .image_dim = dim_dst,
                                          .image_array = !dst_is_buf);
         }
         nir_pop_if(b, NULL);

         if (key->block_based) {
            /* Must define the phi first so we validate. */
            nir_def *phi = nir_if_phi(b, value1, value2);
            nir_def *mask = nir_imm_intN_t(b, 1 << s, 16);

            nir_store_local_pixel_agx(b, phi, mask, lid, .base = 0,
                                      .write_mask = 0xf, .format = isa_format,
                                      .explicit_coord = true);
         }
      }
   }

   if (key->block_based) {
      assert(!dst_is_buf);

      nir_barrier(b, .execution_scope = SCOPE_WORKGROUP);

      nir_push_if(b, nir_ball(b, nir_ieq_imm(b, lid, 0)));
      {
         nir_image_deref_store_block_agx(
            b, image_deref, local_offset, dst_coord, .format = isa_format,
            .image_dim = dim_2d, .image_array = true, .explicit_coord = true);
      }
      nir_pop_if(b, NULL);
      b->shader->info.cs.image_block_size_per_thread_agx =
         util_format_get_blocksize(key->dst_format);
   }

   return b->shader;
}

static VkResult
get_image_copy_descriptor_set_layout(struct vk_device *device,
                                     struct vk_meta_device *meta,
                                     VkDescriptorSetLayout *layout_out,
                                     enum copy_type type)
{
   const char *keys[] = {
      [IMG2BUF] = "vk-meta-copy-image-to-buffer-descriptor-set-layout",
      [BUF2IMG] = "vk-meta-copy-buffer-to-image-descriptor-set-layout",
      [IMG2IMG] = "vk-meta-copy-image-to-image-descriptor-set-layout",
   };

   VkDescriptorSetLayout from_cache = vk_meta_lookup_descriptor_set_layout(
      meta, keys[type], strlen(keys[type]));
   if (from_cache != VK_NULL_HANDLE) {
      *layout_out = from_cache;
      return VK_SUCCESS;
   }

   const VkDescriptorSetLayoutBinding bindings[] = {
      {
         .binding = BINDING_OUTPUT,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
      {
         .binding = BINDING_INPUT,
         /* Image sources are written as SAMPLED_IMAGE. On G18G a sampled
          * image binding keeps its heap index at +68, a texel buffer one at
          * +4, and the shader addresses the binding by this declared type:
          * declaring a texel buffer made image-source copies fetch through a
          * garbage heap index (correct only for a 64-texel-wide image). */
         .descriptorType =
            agx_chip_is_agx3d(container_of(device, struct hk_device, vk)->dev.chip) &&
                  type != BUF2IMG
               ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
               : VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };

   const VkDescriptorSetLayoutCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   };

   return vk_meta_create_descriptor_set_layout(device, meta, &info, keys[type],
                                               strlen(keys[type]), layout_out);
}

static VkResult
get_image_copy_pipeline_layout(struct vk_device *device,
                               struct vk_meta_device *meta,
                               struct vk_meta_image_copy_key *key,
                               VkDescriptorSetLayout set_layout,
                               VkPipelineLayout *layout_out,
                               enum copy_type type)
{
   const char *keys[] = {
      [IMG2BUF] = "vk-meta-copy-image-to-buffer-pipeline-layout",
      [BUF2IMG] = "vk-meta-copy-buffer-to-image-pipeline-layout",
      [IMG2IMG] = "vk-meta-copy-image-to-image-pipeline-layout",
   };

   VkPipelineLayout from_cache =
      vk_meta_lookup_pipeline_layout(meta, keys[type], strlen(keys[type]));
   if (from_cache != VK_NULL_HANDLE) {
      *layout_out = from_cache;
      return VK_SUCCESS;
   }

   VkPipelineLayoutCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
   };

   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0,
      .size = sizeof(struct vk_meta_push_data),
   };

   info.pushConstantRangeCount = 1;
   info.pPushConstantRanges = &push_range;

   return vk_meta_create_pipeline_layout(device, meta, &info, keys[type],
                                         strlen(keys[type]), layout_out);
}

static VkResult
get_image_copy_pipeline(struct vk_device *device, struct vk_meta_device *meta,
                        const struct vk_meta_image_copy_key *key,
                        VkPipelineLayout layout, VkPipeline *pipeline_out)
{
   VkPipeline from_cache = vk_meta_lookup_pipeline(meta, key, sizeof(*key));
   if (from_cache != VK_NULL_HANDLE) {
      *pipeline_out = from_cache;
      return VK_SUCCESS;
   }

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      /* Native LDDEV/STDEV transfer raw packed bytes; they do not implement
       * AGX2's component-wise formatted conversion from four 32-bit values.
       * The existing NIR pack/unpack path retains a single aligned raw store.
       * Meta pipelines are cached per device, so no extra key is needed. */
      .nir = build_image_copy_shader(key,
         !agx_chip_agx3_path(container_of(device, struct hk_device, vk)->dev.chip),
         agx_chip_is_agx3d(container_of(device, struct hk_device, vk)->dev.chip)),
   };
   const VkPipelineShaderStageCreateInfo cs_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .pNext = &nir_info,
      .stage = VK_SHADER_STAGE_COMPUTE_BIT,
      .pName = "main",
   };

   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = cs_info,
      .layout = layout,
   };

   VkResult result = vk_meta_create_compute_pipeline(
      device, meta, &info, key, sizeof(*key), pipeline_out);
   ralloc_free(nir_info.nir);

   return result;
}

static void
hk_meta_copy_image_to_buffer2(struct vk_command_buffer *cmd,
                              struct vk_meta_device *meta,
                              const VkCopyImageToBufferInfo2 *pCopyBufferInfo)
{
   VK_FROM_HANDLE(vk_image, image, pCopyBufferInfo->srcImage);
   VK_FROM_HANDLE(vk_image, src_image, pCopyBufferInfo->srcImage);
   VK_FROM_HANDLE(hk_buffer, buffer, pCopyBufferInfo->dstBuffer);

   struct vk_device *device = cmd->base.device;
   const struct vk_device_dispatch_table *disp = &device->dispatch_table;

   VkResult result;

   VkDescriptorSetLayout set_layout;
   result =
      get_image_copy_descriptor_set_layout(device, meta, &set_layout, IMG2BUF);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(cmd, result);
      return;
   }

   VkPipelineLayout pipeline_layout;
   result = get_image_copy_pipeline_layout(device, meta, NULL, set_layout,
                                           &pipeline_layout, IMG2BUF);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(cmd, result);
      return;
   }

   bool per_layer = hk_copy_format_is_blocked(image->format);
   bool have_pipeline = false;
   struct vk_meta_image_copy_key bound_key = {0};
   VkPipeline bound_pipeline = VK_NULL_HANDLE;
   bool have_view = false;
   struct hk_meta_copy_view_key bound_view_key = {0};

   for (unsigned i = 0; i < pCopyBufferInfo->regionCount; ++i) {
      const VkBufferImageCopy2 *region = &pCopyBufferInfo->pRegions[i];

      unsigned layers = MAX2(region->imageExtent.depth,
                             vk_image_subresource_layer_count(
                                src_image, &region->imageSubresource));
      unsigned layer_iters = per_layer ? layers : 1;

      for (unsigned layer_offs = 0; layer_offs < layer_iters; ++layer_offs) {

         VkImageAspectFlags aspect = region->imageSubresource.aspectMask;
         VkFormat aspect_fmt = aspect_format(image->format, aspect);
         /* M5 reads uncompressed colour through the same integer alias as
          * G17P: a canonical R9G9B9E5_FLOAT (or UNORM) view decodes and
          * re-encodes, which renormalizes shared-exponent texels and is not
          * the bit-exact copy Vulkan specifies (queue_transfer e5b9g9r9). */
         const enum agx_chip chip =
            container_of(device, struct hk_device, vk)->dev.chip;
         const bool g17p_color =
            agx_chip_agx3_path(chip) &&
            !vk_format_is_depth_or_stencil(image->format);
         const struct hk_image *hk_image =
            container_of(image, struct hk_image, vk);
         const unsigned plane = hk_image_aspects_to_plane(hk_image, aspect);
         /* Lossless compression is channel-layout dependent. The packed-word
          * alias used for plain G17P copies is incompatible with, for example,
          * a compressed RGBA8 image. Preserve its compression class. */
         VkFormat canonical =
            !g17p_color
               ? hk_meta_compute_copy_format(
                    device, aspect_fmt,
                    hk_image->planes[plane].layout.compressed)
            : hk_image->planes[plane].layout.compressed
               ? hk_meta_compressed_copy_format(aspect_fmt)
               : hk_meta_bitwise_copy_format(aspect_fmt);

         uint32_t blocksize_B =
            util_format_get_blocksize(hk_format_to_pipe_format(canonical));

         enum pipe_format p_format = hk_format_to_pipe_format(image->format);

         unsigned row_extent = util_format_get_nblocksx(
                                  p_format, MAX2(region->bufferRowLength,
                                                 region->imageExtent.width)) *
                               blocksize_B;
         unsigned slice_extent =
            util_format_get_nblocksy(
               p_format,
               MAX2(region->bufferImageHeight, region->imageExtent.height)) *
            row_extent;
         unsigned layer_extent =
            util_format_get_nblocksz(p_format, region->imageExtent.depth) *
            slice_extent;

         bool is_3d = region->imageExtent.depth > 1;

         struct vk_meta_image_copy_key key = {
            .key_type = VK_META_OBJECT_KEY_COPY_IMAGE_TO_BUFFER,
            .type = IMG2BUF,
            .block_size = blocksize_B,
            .nr_samples = image->samples,
            .src_format = hk_format_to_pipe_format(canonical),
            .dst_format = hk_format_to_pipe_format(canonical),
         };

         const struct hk_meta_copy_view_key view_key = {
            .aspect = region->imageSubresource.aspectMask,
            .mip_level = region->imageSubresource.mipLevel,
            .base_layer = MAX2(region->imageOffset.z,
                               region->imageSubresource.baseArrayLayer) +
                          layer_offs,
            .layer_count = per_layer ? 1 : layers,
            .format = canonical,
         };
         if (!have_view ||
             !hk_meta_copy_view_key_equal(&bound_view_key, &view_key)) {
            VkImageView src_view;
            const VkImageViewUsageCreateInfo src_view_usage = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
               .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
            };
            const VkImageViewCreateInfo src_view_info = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
               .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
               .pNext = &src_view_usage,
               .image = pCopyBufferInfo->srcImage,
               .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
               .format = canonical,
               .subresourceRange =
                  {
                     .aspectMask = view_key.aspect,
                     .baseMipLevel = view_key.mip_level,
                     .baseArrayLayer = view_key.base_layer,
                     .layerCount = view_key.layer_count,
                     .levelCount = 1,
                  },
            };

            result =
               vk_meta_create_image_view(cmd, meta, &src_view_info, &src_view);
            if (unlikely(result != VK_SUCCESS)) {
               vk_command_buffer_set_error(cmd, result);
               return;
            }

            VkDescriptorImageInfo src_info = {
               .imageLayout = pCopyBufferInfo->srcImageLayout,
               .imageView = src_view,
            };

            VkWriteDescriptorSet desc_write = {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstSet = 0,
               .dstBinding = BINDING_INPUT,
               .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
               .descriptorCount = 1,
               .pImageInfo = &src_info,
            };

            disp->CmdPushDescriptorSetKHR(vk_command_buffer_to_handle(cmd),
                                          VK_PIPELINE_BIND_POINT_COMPUTE,
                                          pipeline_layout, 0, 1, &desc_write);
            bound_view_key = view_key;
            have_view = true;
         }

         if (!have_pipeline ||
             memcmp(&bound_key, &key, sizeof(key)) != 0) {
            VkPipeline pipeline;
            result = get_image_copy_pipeline(device, meta, &key,
                                             pipeline_layout, &pipeline);
            if (unlikely(result != VK_SUCCESS)) {
               /* The only reason an image<->buffer copy fails with nothing else
                * logged: the internal copy shader samples its source, and if
                * that texture op has no grounded encoding the pipeline never
                * builds. Without this the app just sees the command buffer's
                * deferred error at vkEndCommandBuffer, with nothing naming the
                * site. AGX_MESA_DEBUG=shaders prints the refused opcode. */
               mesa_loge("meta image-copy pipeline unavailable (%d)",
                         (int)result);
               vk_command_buffer_set_error(cmd, result);
               return;
            }

            if (pipeline != bound_pipeline) {
               disp->CmdBindPipeline(vk_command_buffer_to_handle(cmd),
                                     VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
               bound_pipeline = pipeline;
            }
            bound_key = key;
            have_pipeline = true;
         }

         enum pipe_format p_src_fmt =
            hk_format_to_pipe_format(src_image->format);

         struct vk_meta_push_data push = {
            .buffer = hk_buffer_address_rw(buffer, region->bufferOffset),
            .row_extent = row_extent,
            .slice_or_layer_extent = is_3d ? slice_extent : layer_extent,

            .src_offset_el[0] =
               util_format_get_nblocksx(p_src_fmt, region->imageOffset.x),
            .src_offset_el[1] =
               util_format_get_nblocksy(p_src_fmt, region->imageOffset.y),

            .grid_el[0] =
               util_format_get_nblocksx(p_format, region->imageExtent.width),
            .grid_el[1] =
               util_format_get_nblocksy(p_format, region->imageExtent.height),
            .grid_el[2] = per_layer ? 1 : layers,
         };

         push.buffer += push.slice_or_layer_extent * layer_offs;

         disp->CmdPushConstants(vk_command_buffer_to_handle(cmd),
                                pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                sizeof(push), &push);

         disp->CmdDispatch(vk_command_buffer_to_handle(cmd),
                           DIV_ROUND_UP(push.grid_el[0],
                                        32 * copy_texels_per_thread(&key)),
                           DIV_ROUND_UP(push.grid_el[1], 32), push.grid_el[2]);
      }
   }
}

static void
hk_meta_dispatch_to_image(struct vk_command_buffer *cmd,
                          const struct vk_device_dispatch_table *disp,
                          VkPipelineLayout pipeline_layout,
                          struct vk_meta_push_data *push, VkOffset3D offset,
                          VkExtent3D extent, bool per_layer, unsigned layers,
                          enum pipe_format p_dst_fmt, enum pipe_format p_format,
                          bool block_based)
{
   push->dst_offset_el[0] = util_format_get_nblocksx(p_dst_fmt, offset.x);
   push->dst_offset_el[1] = util_format_get_nblocksy(p_dst_fmt, offset.y);
   push->dst_offset_el[2] = 0;

   push->grid_el[0] = util_format_get_nblocksx(p_format, extent.width);
   push->grid_el[1] = util_format_get_nblocksy(p_format, extent.height);
   push->grid_el[2] = per_layer ? 1 : layers;

   if (!block_based &&
       agx_chip_is_agx3d(hk_cmd_buffer_device(
          container_of(cmd, struct hk_cmd_buffer, vk))->dev.chip)) {
      /* Plain image stores index the destination by global invocation id plus
       * dst_offset_el in the kernel: no tile expansion, just cover the grid. */
      disp->CmdPushConstants(vk_command_buffer_to_handle(cmd), pipeline_layout,
                             VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(*push),
                             push);
      disp->CmdDispatch(vk_command_buffer_to_handle(cmd),
                        DIV_ROUND_UP(push->grid_el[0], TILE_WIDTH),
                        DIV_ROUND_UP(push->grid_el[1], TILE_HEIGHT),
                        push->grid_el[2]);
      return;
   }

   unsigned w_el = util_format_get_nblocksx(p_format, extent.width);
   unsigned h_el = util_format_get_nblocksy(p_format, extent.height);

   /* Expand the grid so destinations are in tiles */
   unsigned expanded_x0 = push->dst_offset_el[0] & ~(TILE_WIDTH - 1);
   unsigned expanded_y0 = push->dst_offset_el[1] & ~(TILE_HEIGHT - 1);
   unsigned expanded_x1 = align(push->dst_offset_el[0] + w_el, TILE_WIDTH);
   unsigned expanded_y1 = align(push->dst_offset_el[1] + h_el, TILE_HEIGHT);

   /* TODO: clamp to the destination size to save some redundant threads? */

   disp->CmdPushConstants(vk_command_buffer_to_handle(cmd), pipeline_layout,
                          VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(*push), push);

   disp->CmdDispatch(vk_command_buffer_to_handle(cmd),
                     (expanded_x1 - expanded_x0) / TILE_WIDTH,
                     (expanded_y1 - expanded_y0) / TILE_HEIGHT,
                     push->grid_el[2]);
}

static void
hk_meta_copy_buffer_to_image2(struct vk_command_buffer *cmd,
                              struct vk_meta_device *meta,
                              const struct VkCopyBufferToImageInfo2 *info)
{
   VK_FROM_HANDLE(vk_image, image, info->dstImage);
   VK_FROM_HANDLE(hk_buffer, buffer, info->srcBuffer);

   struct vk_device *device = cmd->base.device;
   const struct vk_device_dispatch_table *disp = &device->dispatch_table;

   VkDescriptorSetLayout set_layout;
   VkResult result =
      get_image_copy_descriptor_set_layout(device, meta, &set_layout, BUF2IMG);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(cmd, result);
      return;
   }

   VkPipelineLayout pipeline_layout;
   result = get_image_copy_pipeline_layout(device, meta, NULL, set_layout,
                                           &pipeline_layout, BUF2IMG);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(cmd, result);
      return;
   }

   bool per_layer = hk_copy_format_is_blocked(image->format);
   bool have_pipeline = false;
   struct vk_meta_image_copy_key bound_key = {0};
   VkPipeline bound_pipeline = VK_NULL_HANDLE;
   bool have_view = false;
   struct hk_meta_copy_view_key bound_view_key = {0};

   for (unsigned r = 0; r < info->regionCount; ++r) {
      const VkBufferImageCopy2 *region = &info->pRegions[r];

      unsigned layers = MAX2(
         region->imageExtent.depth,
         vk_image_subresource_layer_count(image, &region->imageSubresource));
      unsigned layer_iters = per_layer ? layers : 1;

      for (unsigned layer_offs = 0; layer_offs < layer_iters; ++layer_offs) {
         VkImageAspectFlags aspect = region->imageSubresource.aspectMask;
         VkFormat aspect_fmt = aspect_format(image->format, aspect);
         const struct hk_image *hk_image =
            container_of(image, struct hk_image, vk);
         const unsigned plane = hk_image_aspects_to_plane(hk_image, aspect);
         VkFormat canonical = hk_meta_compute_copy_format(
            device, aspect_fmt, hk_image->planes[plane].layout.compressed);
         enum pipe_format p_format = hk_format_to_pipe_format(aspect_fmt);
         uint32_t blocksize_B = util_format_get_blocksize(p_format);
         bool is_3d = region->imageExtent.depth > 1;

         struct vk_meta_image_copy_key key = {
            .key_type = VK_META_OBJECT_KEY_COPY_IMAGE_TO_BUFFER,
            .type = BUF2IMG,
            .block_size = blocksize_B,
            .nr_samples = image->samples,
            .src_format = hk_format_to_pipe_format(canonical),
            .dst_format = hk_format_to_pipe_format(canonical),

            /* TODO: MSAA path */
            .block_based = hk_meta_copy_block_based(cmd, image),
         };

         unsigned row_extent = util_format_get_nblocksx(
                                  p_format, MAX2(region->bufferRowLength,
                                                 region->imageExtent.width)) *
                               blocksize_B;
         unsigned slice_extent =
            util_format_get_nblocksy(
               p_format,
               MAX2(region->bufferImageHeight, region->imageExtent.height)) *
            row_extent;
         unsigned layer_extent =
            util_format_get_nblocksz(p_format, region->imageExtent.depth) *
            slice_extent;

         const struct hk_meta_copy_view_key view_key = {
            .aspect = region->imageSubresource.aspectMask,
            .mip_level = region->imageSubresource.mipLevel,
            .base_layer = MAX2(region->imageOffset.z,
                               region->imageSubresource.baseArrayLayer) +
                          layer_offs,
            .layer_count = per_layer ? 1 : layers,
            .format = canonical,
         };
         if (!have_view ||
             !hk_meta_copy_view_key_equal(&bound_view_key, &view_key)) {
            VkImageView dst_view;
            const VkImageViewUsageCreateInfo dst_view_usage = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
               .usage = VK_IMAGE_USAGE_STORAGE_BIT,
            };
            const VkImageViewCreateInfo dst_view_info = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
               .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
               .pNext = &dst_view_usage,
               .image = info->dstImage,
               .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
               .format = canonical,
               .subresourceRange =
                  {
                     .aspectMask = view_key.aspect,
                     .baseMipLevel = view_key.mip_level,
                     .baseArrayLayer = view_key.base_layer,
                     .layerCount = view_key.layer_count,
                     .levelCount = 1,
                  },
            };

            result =
               vk_meta_create_image_view(cmd, meta, &dst_view_info, &dst_view);
            if (unlikely(result != VK_SUCCESS)) {
               vk_command_buffer_set_error(cmd, result);
               return;
            }

            const VkDescriptorImageInfo dst_info = {
               .imageView = dst_view,
               .imageLayout = info->dstImageLayout,
            };

            VkWriteDescriptorSet desc_write = {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstSet = 0,
               .dstBinding = BINDING_OUTPUT,
               .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
               .descriptorCount = 1,
               .pImageInfo = &dst_info,
            };

            disp->CmdPushDescriptorSetKHR(vk_command_buffer_to_handle(cmd),
                                          VK_PIPELINE_BIND_POINT_COMPUTE,
                                          pipeline_layout, 0, 1, &desc_write);
            bound_view_key = view_key;
            have_view = true;
         }

         if (!have_pipeline ||
             memcmp(&bound_key, &key, sizeof(key)) != 0) {
            VkPipeline pipeline;
            result = get_image_copy_pipeline(device, meta, &key,
                                             pipeline_layout, &pipeline);
            if (unlikely(result != VK_SUCCESS)) {
               /* The only reason an image<->buffer copy fails with nothing else
                * logged: the internal copy shader samples its source, and if
                * that texture op has no grounded encoding the pipeline never
                * builds. Without this the app just sees the command buffer's
                * deferred error at vkEndCommandBuffer, with nothing naming the
                * site. AGX_MESA_DEBUG=shaders prints the refused opcode. */
               mesa_loge("meta image-copy pipeline unavailable (%d)",
                         (int)result);
               vk_command_buffer_set_error(cmd, result);
               return;
            }

            if (pipeline != bound_pipeline) {
               disp->CmdBindPipeline(vk_command_buffer_to_handle(cmd),
                                     VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
               bound_pipeline = pipeline;
            }
            bound_key = key;
            have_pipeline = true;
         }

         struct vk_meta_push_data push = {
            .buffer = hk_buffer_address_ro(buffer, region->bufferOffset),
            .row_extent = row_extent,
            .slice_or_layer_extent = is_3d ? slice_extent : layer_extent,
         };

         push.buffer += push.slice_or_layer_extent * layer_offs;

         hk_meta_dispatch_to_image(cmd, disp, pipeline_layout, &push,
                                   region->imageOffset, region->imageExtent,
                                   per_layer, layers, p_format, p_format,
                                   key.block_based);
      }
   }
}

static void
hk_meta_copy_image2(struct vk_command_buffer *cmd, struct vk_meta_device *meta,
                    const struct VkCopyImageInfo2 *info)
{
   VK_FROM_HANDLE(vk_image, src_image, info->srcImage);
   VK_FROM_HANDLE(vk_image, dst_image, info->dstImage);

   struct vk_device *device = cmd->base.device;
   const struct vk_device_dispatch_table *disp = &device->dispatch_table;

   VkDescriptorSetLayout set_layout;
   VkResult result =
      get_image_copy_descriptor_set_layout(device, meta, &set_layout, BUF2IMG);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(cmd, result);
      return;
   }

   VkPipelineLayout pipeline_layout;
   result = get_image_copy_pipeline_layout(device, meta, NULL, set_layout,
                                           &pipeline_layout, BUF2IMG);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(cmd, result);
      return;
   }

   bool per_layer = hk_copy_format_is_blocked(src_image->format) ||
                    hk_copy_format_is_blocked(dst_image->format);
   bool have_pipeline = false;
   struct vk_meta_image_copy_key bound_key = {0};
   VkPipeline bound_pipeline = VK_NULL_HANDLE;
   bool have_src_view = false, have_dst_view = false;
   struct hk_meta_copy_view_key bound_src_view_key = {0};
   struct hk_meta_copy_view_key bound_dst_view_key = {0};

   for (unsigned r = 0; r < info->regionCount; ++r) {
      const VkImageCopy2 *region = &info->pRegions[r];

      unsigned layers = MAX2(
         vk_image_subresource_layer_count(src_image, &region->srcSubresource),
         region->extent.depth);
      unsigned layer_iters = per_layer ? layers : 1;

      for (unsigned layer_offs = 0; layer_offs < layer_iters; ++layer_offs) {
         u_foreach_bit(aspect, region->srcSubresource.aspectMask) {
            /* We use the source format throughout for consistent scaling with
             * compressed<-->uncompressed copies, where the extents are defined
             * to follow the source.
             */
            VkFormat aspect_fmt = aspect_format(src_image->format, 1 << aspect);
            const struct hk_image *src_hk =
               container_of(src_image, struct hk_image, vk);
            const struct hk_image *dst_hk =
               container_of(dst_image, struct hk_image, vk);
            bool use_dst_aspect_mask =
               vk_format_get_ycbcr_info(dst_image->format) ||
               vk_format_get_ycbcr_info(src_image->format) ||
               (vk_format_is_depth_or_stencil(dst_image->format) &&
                !vk_format_is_depth_or_stencil(src_image->format));

            VkImageAspectFlagBits dst_aspect_mask =
               use_dst_aspect_mask ? region->dstSubresource.aspectMask
                                   : (1 << aspect);
            VkFormat dst_aspect_fmt =
               aspect_format(dst_image->format, dst_aspect_mask);
            const unsigned src_plane =
               hk_image_aspects_to_plane(src_hk, 1 << aspect);
            const unsigned dst_plane =
               hk_image_aspects_to_plane(dst_hk, dst_aspect_mask);
            const bool src_compressed =
               src_hk->planes[src_plane].layout.compressed;
            const bool dst_compressed =
               dst_hk->planes[dst_plane].layout.compressed;
            const bool same_r11_compressed =
               aspect_fmt == dst_aspect_fmt &&
               (src_compressed || dst_compressed);
            VkFormat canonical = hk_meta_compute_copy_format(
               device, aspect_fmt, src_compressed || same_r11_compressed);
            uint32_t blocksize_B =
               util_format_get_blocksize(hk_format_to_pipe_format(canonical));

            struct vk_meta_image_copy_key key = {
               .key_type = VK_META_OBJECT_KEY_COPY_IMAGE_TO_BUFFER,
               .type = IMG2IMG,
               .block_size = blocksize_B,
               .nr_samples = dst_image->samples,
               .src_format = hk_format_to_pipe_format(canonical),
               .dst_format = hk_format_to_pipe_format(hk_meta_compute_copy_format(
                  device, dst_aspect_fmt,
                  dst_compressed || same_r11_compressed)),

               /* TODO: MSAA path */
               .block_based = hk_meta_copy_block_based(cmd, dst_image),
            };

            assert(key.nr_samples == src_image->samples);

            const struct hk_meta_copy_view_key src_view_key = {
               .aspect = region->srcSubresource.aspectMask & (1 << aspect),
               .mip_level = region->srcSubresource.mipLevel,
               .base_layer = MAX2(region->srcOffset.z,
                                  region->srcSubresource.baseArrayLayer) +
                             layer_offs,
               .layer_count = per_layer ? 1 : layers,
               .format = canonical,
            };
            const struct hk_meta_copy_view_key dst_view_key = {
               .aspect = dst_aspect_mask,
               .mip_level = region->dstSubresource.mipLevel,
               .base_layer = MAX2(region->dstOffset.z,
                                  region->dstSubresource.baseArrayLayer) +
                             layer_offs,
               .layer_count = per_layer ? 1 : layers,
               .format = vk_format_from_pipe_format(key.dst_format),
            };

            VkWriteDescriptorSet desc_writes[2];
            VkDescriptorImageInfo src_info = {0};
            VkDescriptorImageInfo dst_info = {0};
            uint32_t write_count = 0;

            if (!have_src_view ||
                !hk_meta_copy_view_key_equal(&bound_src_view_key,
                                             &src_view_key)) {
               VkImageView src_view;
               const VkImageViewUsageCreateInfo src_view_usage = {
                  .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
                  .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
               };
               const VkImageViewCreateInfo src_view_info = {
                  .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                  .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
                  .pNext = &src_view_usage,
                  .image = info->srcImage,
                  .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                  .format = src_view_key.format,
                  .subresourceRange =
                     {
                        .aspectMask = src_view_key.aspect,
                        .baseMipLevel = src_view_key.mip_level,
                        .baseArrayLayer = src_view_key.base_layer,
                        .layerCount = src_view_key.layer_count,
                        .levelCount = 1,
                     },
               };

               result = vk_meta_create_image_view(cmd, meta, &src_view_info,
                                                  &src_view);
               if (unlikely(result != VK_SUCCESS)) {
                  vk_command_buffer_set_error(cmd, result);
                  return;
               }

               src_info = (VkDescriptorImageInfo){
                  .imageView = src_view,
                  .imageLayout = info->srcImageLayout,
               };
               desc_writes[write_count++] = (VkWriteDescriptorSet){
                  .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                  .dstSet = 0,
                  .dstBinding = BINDING_INPUT,
                  .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                  .descriptorCount = 1,
                  .pImageInfo = &src_info,
               };
               bound_src_view_key = src_view_key;
               have_src_view = true;
            }

            if (!have_dst_view ||
                !hk_meta_copy_view_key_equal(&bound_dst_view_key,
                                             &dst_view_key)) {
               VkImageView dst_view;
               const VkImageViewUsageCreateInfo dst_view_usage = {
                  .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
                  .usage = VK_IMAGE_USAGE_STORAGE_BIT,
               };
               const VkImageViewCreateInfo dst_view_info = {
                  .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                  .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
                  .pNext = &dst_view_usage,
                  .image = info->dstImage,
                  .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                  .format = dst_view_key.format,
                  .subresourceRange =
                     {
                        .aspectMask = dst_view_key.aspect,
                        .baseMipLevel = dst_view_key.mip_level,
                        .baseArrayLayer = dst_view_key.base_layer,
                        .layerCount = dst_view_key.layer_count,
                        .levelCount = 1,
                     },
               };

               result = vk_meta_create_image_view(cmd, meta, &dst_view_info,
                                                  &dst_view);
               if (unlikely(result != VK_SUCCESS)) {
                  vk_command_buffer_set_error(cmd, result);
                  return;
               }

               dst_info = (VkDescriptorImageInfo){
                  .imageView = dst_view,
                  .imageLayout = info->dstImageLayout,
               };
               desc_writes[write_count++] = (VkWriteDescriptorSet){
                  .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                  .dstSet = 0,
                  .dstBinding = BINDING_OUTPUT,
                  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                  .descriptorCount = 1,
                  .pImageInfo = &dst_info,
               };
               bound_dst_view_key = dst_view_key;
               have_dst_view = true;
            }

            if (write_count) {
               disp->CmdPushDescriptorSetKHR(
                  vk_command_buffer_to_handle(cmd),
                  VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0,
                  write_count, desc_writes);
            }

            if (!have_pipeline ||
                memcmp(&bound_key, &key, sizeof(key)) != 0) {
               VkPipeline pipeline;
               result = get_image_copy_pipeline(device, meta, &key,
                                                pipeline_layout, &pipeline);
               if (unlikely(result != VK_SUCCESS)) {
                  vk_command_buffer_set_error(cmd, result);
                  return;
               }

               if (pipeline != bound_pipeline) {
                  disp->CmdBindPipeline(vk_command_buffer_to_handle(cmd),
                                        VK_PIPELINE_BIND_POINT_COMPUTE,
                                        pipeline);
                  bound_pipeline = pipeline;
               }
               bound_key = key;
               have_pipeline = true;
            }

            enum pipe_format p_src_fmt =
               hk_format_to_pipe_format(src_image->format);
            enum pipe_format p_dst_fmt =
               hk_format_to_pipe_format(dst_image->format);
            enum pipe_format p_format = hk_format_to_pipe_format(aspect_fmt);

            struct vk_meta_push_data push = {
               .src_offset_el[0] =
                  util_format_get_nblocksx(p_src_fmt, region->srcOffset.x),
               .src_offset_el[1] =
                  util_format_get_nblocksy(p_src_fmt, region->srcOffset.y),
            };

            hk_meta_dispatch_to_image(cmd, disp, pipeline_layout, &push,
                                      region->dstOffset, region->extent,
                                      per_layer, layers, p_dst_fmt, p_format,
                                      key.block_based);
         }
      }
   }
}

/* Copy through integer views to preserve every bit, including normalized
 * channel precision, floating-point NaN payloads and YCbCr padding bits.
 * Compressed images use one integer texel per 8- or 16-byte block.
 */
static inline VkFormat
hk_meta_bitwise_copy_format(VkFormat format)
{
   switch (vk_format_get_blocksize(format)) {
   case 1:
      return VK_FORMAT_R8_UINT;
   case 2:
      return VK_FORMAT_R16_UINT;
   case 4:
      return VK_FORMAT_R32_UINT;
   case 8:
      return VK_FORMAT_R32G32_UINT;
   case 16:
      return VK_FORMAT_R32G32B32A32_UINT;
   default:
      return format;
   }
}

static inline struct vk_meta_copy_image_properties
hk_meta_copy_get_image_properties(struct hk_image *img, struct hk_device *dev,
                                  bool g17p, bool msaa_depth_stencil_aspect_views)
{
   const bool agx2 =
      agx_chip_isa_encoding(dev->dev.chip) == AGX_ISA_ENCODING_AGX2;
   /* A split depth/stencil image has separate depth and stencil planes. The
    * interleaved R32G32_UINT alias below is a colour view, which selects
    * image plane 0 (the depth plane) for both aspects, so on M5 copy each
    * plane through its own raw alias at every sample count. So does a
    * compressed depth plane (2x on M4 Pro): the alias is a different
    * compression class. */
   const bool aspect_views =
      g17p && hk_split_depth_stencil(img->vk.format) &&
      (img->vk.samples == VK_SAMPLE_COUNT_1_BIT ||
       msaa_depth_stencil_aspect_views || img->planes[0].layout.compressed ||
       agx_dev_g15_legacy_zls_compression_restricted(&dev->dev));
   /* Keep the existing multisample render-target formats: G17P's native
    * multisample tile path does not support these integer aliases yet. */
   g17p &= img->vk.samples == VK_SAMPLE_COUNT_1_BIT;
   struct vk_meta_copy_image_properties props = {
      .tile_size = {16, 16, 1},
      /* D32/S8 and D16/S8 are separate allocations on AGX2 too. Selecting
       * COLOR instead of the original aspect would view the depth plane as
       * interleaved RG32 data and lose the stencil plane altogether. */
      .depth_stencil_aspect_views =
         aspect_views || (agx2 && hk_split_depth_stencil(img->vk.format)),
   };
   const struct vk_format_ycbcr_info *ycbcr =
      vk_format_get_ycbcr_info(img->vk.format);

   if (ycbcr && ycbcr->n_planes > 1) {
      assert(ycbcr->n_planes <= ARRAY_SIZE(props.plane));
      for (uint32_t plane = 0; plane < ycbcr->n_planes; ++plane) {
         const VkFormat format = ycbcr->planes[plane].format;
         props.plane[plane].view_format =
            g17p ? hk_meta_bitwise_copy_format(format) : format;
      }
   } else if (!vk_format_is_depth_or_stencil(img->vk.format)) {
      /* vk_meta_copy_image_properties documents that view_format "must not be
       * compressed": the common copy shaders convert texels with
       * nir_format_{pack,unpack}_rgba, which accept only UTIL_FORMAT_LAYOUT_PLAIN
       * and abort on a block-compressed description.  A compressed image is
       * therefore copied through its uncompressed block-sized twin, which
       * hk_image_view already builds (it divides the extent by the block and
       * offsets into the level), and which makes the copy the bit-exact one
       * Vulkan specifies for compressed/uncompressed pairs.
       *
       * Only G17P reached this: hk_CmdCopyImage2 routes every G17P copy
       * through the graphics meta path, while AGX2 uses the compute path for
       * all but a few destinations.
       * G17P also uses integer aliases for uncompressed copies: a normalized
       * render target may round the copied values or untouched pixels reloaded
       * by the background shader, violating the bit-exact copy contract.
       */
      if (g17p && img->planes[0].layout.compressed) {
         /* R32_UINT and RGBA8_UINT have the same texel size but different
          * lossless compression classes. Uploads and image copies must write
          * the channel layout that ordinary image views will consume. */
         props.color.view_format = hk_meta_compressed_copy_format(img->vk.format);
         assert(ail_formats_compatible(
            img->planes[0].layout.format,
            hk_format_to_pipe_format(props.color.view_format)));
      } else {
         props.color.view_format =
            (g17p || hk_agx2_packed_float_copy(dev->dev.chip, img->vk.format) ||
             vk_format_is_compressed(img->vk.format))
               ? hk_meta_bitwise_copy_format(img->vk.format)
               : img->vk.format;
      }

      /* That uncompressed view addresses one level of a block-compressed
       * image as a standalone image (hk_image_view.c), so it reaches one
       * layer only: the layer stride the hardware derives for it is not the
       * image's. G17P copies one layer or slice per region, so view just
       * that one. */
      props.copied_layers_src_view =
         g17p && vk_format_is_compressed(img->vk.format);
   } else {
      switch (img->vk.format) {
      case VK_FORMAT_S8_UINT:
         props.stencil.view_format = VK_FORMAT_R8_UINT;
         props.stencil.component_mask = BITFIELD_MASK(1);
         break;
      case VK_FORMAT_D32_SFLOAT_S8_UINT:
      case VK_FORMAT_D16_UNORM_S8_UINT:
         if (props.depth_stencil_aspect_views) {
            /* Internal views preserve the selected backing plane and use
             * its raw element width, not the interleaved API format. */
            props.depth.view_format = img->vk.format == VK_FORMAT_D16_UNORM_S8_UINT
                                         ? VK_FORMAT_R16_UINT : VK_FORMAT_R32_UINT;
            props.depth.component_mask = BITFIELD_BIT(0);
            props.stencil.view_format = VK_FORMAT_R8_UINT;
            props.stencil.component_mask = BITFIELD_BIT(0);
            break;
         }
         props.depth.view_format = VK_FORMAT_R32G32_UINT;
         props.depth.component_mask = BITFIELD_BIT(0);
         props.stencil.view_format = VK_FORMAT_R32G32_UINT;
         props.stencil.component_mask = BITFIELD_BIT(1);
         break;
      case VK_FORMAT_D16_UNORM:
         props.depth.view_format = VK_FORMAT_R16_UINT;
         props.depth.component_mask = BITFIELD_BIT(0);
         break;
      case VK_FORMAT_D32_SFLOAT:
         props.depth.view_format = VK_FORMAT_R32_UINT;
         props.depth.component_mask = BITFIELD_BIT(0);
         break;
      default:
         UNREACHABLE("Invalid ZS format");
      }
   }

   return props;
}

/*
 * G17P has no general compute imageblock path yet, so the common Vulkan meta
 * blitter turns every mip level into a separate render firmware job.  STK and
 * GTK generate complete mip chains for hundreds of small RGBA/BGRA images at
 * startup; making each level a render is thousands of jobs before the first
 * frame can be presented.
 *
 * Use raw AIL compute kernels for complete half-size UNORM8 mip levels in the
 * same RGBA or BGRA format (or 1x along an axis already at one pixel).  Odd
 * extents use CPU-built Q8 coordinate tables matching G17P's linear sampler,
 * so their device path has no divide or 64-bit arithmetic.  The fallback
 * remains the general graphics meta path, so this does not narrow Vulkan
 * functionality.
 */
static bool
hk_g17p_compute_blit_format(enum agx_chip chip, VkFormat format)
{
   return hk_g17p_mip_blit_format_supported(chip, format);
}

static bool
hk_g17p_compute_blit_region_supported(enum agx_chip chip,
                                      const struct hk_image *src,
                                      const struct hk_image *dst,
                                      const VkImageBlit2 *region,
                                      VkFilter filter, bool compressed)
{
   if (filter != VK_FILTER_LINEAR || src->vk.image_type != VK_IMAGE_TYPE_2D ||
       dst->vk.image_type != VK_IMAGE_TYPE_2D ||
       src->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       dst->vk.samples != VK_SAMPLE_COUNT_1_BIT || src->plane_count != 1 ||
       dst->plane_count != 1 ||
       src->planes[0].layout.tiling != AIL_TILING_GPU ||
       dst->planes[0].layout.tiling != AIL_TILING_GPU ||
       (!compressed && (src->planes[0].layout.compressed ||
                        dst->planes[0].layout.compressed)) ||
       src->vk.format != dst->vk.format ||
       !hk_g17p_compute_blit_format(chip, src->vk.format) ||
       region->srcSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
       region->dstSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
       region->srcSubresource.mipLevel >= src->vk.mip_levels ||
       region->dstSubresource.mipLevel >= dst->vk.mip_levels)
      return false;

   const uint32_t src_layers =
      vk_image_subresource_layer_count(&src->vk, &region->srcSubresource);
   const uint32_t dst_layers =
      vk_image_subresource_layer_count(&dst->vk, &region->dstSubresource);
   if (src_layers == 0 || src_layers != dst_layers ||
       region->srcSubresource.baseArrayLayer > src->vk.array_layers ||
       src_layers > src->vk.array_layers - region->srcSubresource.baseArrayLayer ||
       region->dstSubresource.baseArrayLayer > dst->vk.array_layers ||
       dst_layers > dst->vk.array_layers - region->dstSubresource.baseArrayLayer)
      return false;

   if (src == dst &&
       region->srcSubresource.mipLevel == region->dstSubresource.mipLevel) {
      const uint32_t sb = region->srcSubresource.baseArrayLayer;
      const uint32_t db = region->dstSubresource.baseArrayLayer;
      if (sb < db + dst_layers && db < sb + src_layers)
         return false;
   }

   const uint64_t src_base = hk_image_base_address(src, 0);
   const uint64_t dst_base = hk_image_base_address(dst, 0);
   if (!src_base || !dst_base)
      return false;
   if (src != dst &&
       hk_g17p_va_ranges_overlap(src_base, src->planes[0].layout.size_B,
                                 dst_base, dst->planes[0].layout.size_B))
      return false;

   if ((src->vk.array_layers > 1 && !src->planes[0].layout.layer_stride_B) ||
       (dst->vk.array_layers > 1 && !dst->planes[0].layout.layer_stride_B))
      return false;

   const VkOffset3D s0 = region->srcOffsets[0];
   const VkOffset3D s1 = region->srcOffsets[1];
   const VkOffset3D d0 = region->dstOffsets[0];
   const VkOffset3D d1 = region->dstOffsets[1];
   if (s0.x != 0 || s0.y != 0 || s0.z != 0 || s1.z != 1 ||
       d0.x != 0 || d0.y != 0 || d0.z != 0 || d1.z != 1 ||
       s1.x <= 0 || s1.y <= 0 || d1.x <= 0 || d1.y <= 0)
      return false;

   const uint32_t width = (uint32_t)d1.x;
   const uint32_t height = (uint32_t)d1.y;
   const uint32_t src_width = (uint32_t)s1.x;
   const uint32_t src_height = (uint32_t)s1.y;
   const uint32_t src_mip_w =
      u_minify(src->vk.extent.width, region->srcSubresource.mipLevel);
   const uint32_t src_mip_h =
      u_minify(src->vk.extent.height, region->srcSubresource.mipLevel);
   const uint32_t dst_mip_w =
      u_minify(dst->vk.extent.width, region->dstSubresource.mipLevel);
   const uint32_t dst_mip_h =
      u_minify(dst->vk.extent.height, region->dstSubresource.mipLevel);
   if (src_width > src_mip_w || src_height > src_mip_h ||
       width > dst_mip_w || height > dst_mip_h)
      return false;

   const bool scale_x =
      src_width == width || src_width == (uint64_t)width * 2 ||
      src_width == (uint64_t)width * 2 + 1;
   const bool scale_y =
      src_height == height || src_height == (uint64_t)height * 2 ||
      src_height == (uint64_t)height * 2 + 1;
   return scale_x && scale_y &&
          (src_width != width || src_height != height) &&
          src_width <= UINT16_MAX + 1u && src_height <= UINT16_MAX + 1u &&
          (uint64_t)width * height <= UINT32_MAX;
}

static bool
hk_g17p_compute_blit_supported(const struct hk_device *dev,
                               const struct hk_image *src,
                               const struct hk_image *dst,
                               const VkBlitImageInfo2 *info)
{
   if (!agx_chip_native_agx3(dev->dev.chip) || info->regionCount == 0)
      return false;

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      if (!hk_g17p_compute_blit_region_supported(
             dev->dev.chip, src, dst, &info->pRegions[r], info->filter, false))
         return false;
   }
   return true;
}

/*
 * Compute downsample into or out of a GPU-tiled image with compression.
 *
 * A compressed G17P colour image is otherwise written only through the PBE,
 * so a linear blit into one is a render pass per region: a GL
 * glGenerateMipmap of a 1080p target becomes ten dependent passes where an
 * uncompressed one takes the libagx_mipmap_unorm8x4 dispatches above.
 *
 * Here one dispatch per region reads the source level through the texture
 * unit, which decodes whatever state its tiles are in, writes the
 * destination texels raw in the GPU-tiled layout, and, when the destination
 * level is compressed, sets each of its 16x16 metadata tiles to the
 * uncompressed mode (ail_tile_mode_uncompressed()). That is the state
 * libagx_decompress leaves a tile in on AGX2; on G17P libagx_fast_clear
 * writes the same metadata words, indexed the same way, with the solid
 * mode. The tests/g17p_vulkan_compressed_mip_blit.c readback checks the
 * uncompressed mode on hardware. Reads, background loads and render passes
 * then treat the level as usual, and a pass that stores a tile
 * recompresses it.
 *
 * The arithmetic is libagx_mipmap_unorm8x4_odd's, which reproduces the
 * linear blit exactly. Exact 2x and 1x axes take its weights (128 and 0)
 * directly instead of from a table.
 */
static bool
hk_compressed_mip_blit_supported(const struct hk_device *dev,
                                  const struct hk_image *src,
                                  const struct hk_image *dst,
                                  const VkBlitImageInfo2 *info)
{
   /* AGX2 uses the same rectangular Morton metadata indexing and replicated
    * uncompressed tile mode as libagx_fast_clear and libagx_decompress. */
   const enum agx_chip chip = dev->dev.chip;
   const bool agx2 =
      agx_chip_isa_encoding(chip) == AGX_ISA_ENCODING_AGX2 &&
      agx_chip_command_stream_generation(chip) == AGX_CS_GENERATION_AGX2;
   if ((!agx2 && !agx_chip_native_agx3(chip)) ||
       info->regionCount == 0 ||
       !(src->planes[0].layout.compressed || dst->planes[0].layout.compressed))
      return false;

   for (uint32_t i = 0; i < 2; ++i) {
      const struct ail_layout *layout =
         i ? &dst->planes[0].layout : &src->planes[0].layout;
      if (layout->compressed && layout->policy == AIL_LAYOUT_POLICY_M5)
         return false;
   }

   if (!hk_g17p_compute_blit_format(chip, src->vk.format))
      return false;

   const bool fp16 = src->vk.format == VK_FORMAT_R16G16B16A16_SFLOAT;
   const VkFormat src_view_fmt =
      fp16 ? VK_FORMAT_R16G16B16A16_SFLOAT
           : hk_meta_compressed_copy_format(src->vk.format);
   if (!ail_is_view_compatible(&src->planes[0].layout,
                               hk_format_to_pipe_format(src_view_fmt)))
      return false;

   if (dst->planes[0].layout.compressed) {
      const struct ail_tile meta_tile =
         ail_metadata_tile(&dst->planes[0].layout);
      if (meta_tile.width_el != 16 || meta_tile.height_el != 16)
         return false;
      if (dst->vk.array_layers > 1 &&
          !dst->planes[0].layout.compression_layer_stride_B)
         return false;
   }

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageBlit2 *region = &info->pRegions[r];
      if (!hk_g17p_compute_blit_region_supported(chip, src, dst, region,
                                                 info->filter, true))
         return false;

      /* Marking a level's tiles uncompressed or writing whole compressed
       * 32x32 tiles needs all of its texels. Large compressed levels that
       * cannot take the compressed compute block-mip path fall back to a
       * render pass so they stay compressed. */
      const uint32_t level = region->dstSubresource.mipLevel;
      const uint32_t width = u_minify(dst->vk.extent.width, level);
      const uint32_t height = u_minify(dst->vk.extent.height, level);
      const uint32_t src_width = (uint32_t)region->srcOffsets[1].x;
      const uint32_t src_height = (uint32_t)region->srcOffsets[1].y;
      if (ail_is_level_logically_compressed(&dst->planes[0].layout, level) &&
          ((uint32_t)region->dstOffsets[1].x != width ||
           (uint32_t)region->dstOffsets[1].y != height ||
           hk_g17p_compressed_mip_level_through_pbe_format(
              chip, dst->vk.format, src_width, src_height, width, height)))
         return false;
   }
   return true;
}

#define HK_G17P_MIP_WG_SIZE 16

struct hk_g17p_mip_key {
   enum hk_meta_object_key_type key_type;
   bool odd;
   bool exact_2x2;
   bool metadata;
   bool aligned_16;
   bool tile_64x64;
   bool pairs;
   bool fp16;
   uint8_t pad;
};
static_assert(sizeof(struct hk_g17p_mip_key) == 12,
              "G17P mip pipeline key must have no implicit padding");

struct hk_g17p_mip_push {
   uint64_t dst;
   uint64_t metadata;
   uint64_t axis;
   uint32_t width;
   uint32_t height;
   uint32_t scale_x;
   uint32_t scale_y;
   uint32_t tiles_per_row;
   uint32_t tile_width_log2;
   uint32_t tile_height_log2;
   uint32_t metadata_interleave_bits;
   uint32_t metadata_major_is_x;
   uint32_t uncompressed_mode;
};
static_assert(sizeof(struct hk_g17p_mip_push) == 64,
              "G17P mip push data must be tightly packed");

#define mip_push(b, field)                                                     \
   nir_load_push_constant(                                                     \
      b, 1, sizeof(((struct hk_g17p_mip_push *)0)->field) * 8,                 \
      nir_imm_int(b, offsetof(struct hk_g17p_mip_push, field)))

/* x with a zero bit inserted above each of its low 16 bits */
static nir_def *
hk_nir_spread_bits(nir_builder *b, nir_def *v)
{
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 8)), 0x00ff00ff);
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 4)), 0x0f0f0f0f);
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 2)), 0x33333333);
   return nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 1)), 0x55555555);
}

/* The even bits of the low 8 bits of v, packed: inverse of the spread */
static nir_def *
hk_nir_compact_bits_8(nir_builder *b, nir_def *v)
{
   v = nir_iand_imm(b, v, 0x55);
   v = nir_iand_imm(b, nir_ior(b, v, nir_ushr_imm(b, v, 1)), 0x33);
   return nir_iand_imm(b, nir_ior(b, v, nir_ushr_imm(b, v, 2)), 0x0f);
}

static nir_def *
hk_nir_mip_unorm8_2x2(nir_builder *b, nir_def *const texels[4], unsigned c)
{
   nir_def *sum = nir_iadd(
      b,
      nir_iadd(b, nir_channel(b, texels[0], c),
               nir_channel(b, texels[1], c)),
      nir_iadd(b, nir_channel(b, texels[2], c),
               nir_channel(b, texels[3], c)));
   /* Bit-exact match for the general fixed4 ties-toward-128 rounding
    * when all four weights are 16384 (sum in 0..1020):
    *   sum <= 511 -> (sum + 2) >> 2 (0.5 ties round up toward 128)
    *   sum >= 512 -> (sum + 1) >> 2 (0.5 ties round down toward 128) */
   return nir_ushr_imm(
      b, nir_isub(b, nir_iadd_imm(b, sum, 2), nir_ushr_imm(b, sum, 9)),
      2);
}

/* One destination texel at (x, y), packed as four 8-bit channels (u32) or
 * four IEEE-754 binary16 channels (uvec2) when key->fp16 is set. */
static nir_def *
hk_g17p_mip_texel(nir_builder *b, const struct hk_g17p_mip_key *key,
                  nir_variable *texture, nir_def *x, nir_def *y,
                  nir_def *width)
{
   nir_def *x0, *y0, *x1, *y1;
   nir_def *wx = NULL, *wy = NULL, *ix = NULL, *iy = NULL;
   nir_def *weights[4] = {NULL};

   if (key->exact_2x2) {
      x0 = nir_ishl_imm(b, x, 1);
      y0 = nir_ishl_imm(b, y, 1);
      x1 = nir_ior_imm(b, x0, 1);
      y1 = nir_ior_imm(b, y0, 1);
   } else {
      if (key->odd) {
         nir_def *axis = mip_push(b, axis);
         nir_def *x_entry = nir_load_global(
            b, 1, 32, nir_iadd(b, axis, nir_u2u64(b, nir_imul_imm(b, x, 4))),
            .align_mul = 4);
         nir_def *y_entry = nir_load_global(
            b, 1, 32,
            nir_iadd(b, axis,
                     nir_u2u64(b, nir_imul_imm(b, nir_iadd(b, width, y), 4))),
            .align_mul = 4);
         x0 = nir_iand_imm(b, x_entry, 0xffff);
         y0 = nir_iand_imm(b, y_entry, 0xffff);
         wx = nir_iand_imm(b, nir_ushr_imm(b, x_entry, 16), 0xff);
         wy = nir_iand_imm(b, nir_ushr_imm(b, y_entry, 16), 0xff);
      } else {
         nir_def *scale_x = mip_push(b, scale_x);
         nir_def *scale_y = mip_push(b, scale_y);
         x0 = nir_imul(b, x, scale_x);
         y0 = nir_imul(b, y, scale_y);
         wx = nir_ishl_imm(b, nir_iadd_imm(b, scale_x, -1), 7);
         wy = nir_ishl_imm(b, nir_iadd_imm(b, scale_y, -1), 7);
      }

      x1 = nir_iadd(b, x0, nir_b2i32(b, nir_ine_imm(b, wx, 0)));
      y1 = nir_iadd(b, y0, nir_b2i32(b, nir_ine_imm(b, wy, 0)));
      ix = nir_isub(b, nir_imm_int(b, 256), wx);
      iy = nir_isub(b, nir_imm_int(b, 256), wy);

      if (!key->fp16) {
         weights[0] = nir_imul(b, ix, iy);
         weights[1] = nir_imul(b, wx, iy);
         weights[2] = nir_imul(b, ix, wy);
         weights[3] = nir_imul(b, wx, wy);
      }
   }

   nir_def *zero = nir_imm_int(b, 0);
   nir_def *coords[4] = {
      nir_vec3(b, x0, y0, zero),
      nir_vec3(b, x1, y0, zero),
      nir_vec3(b, x0, y1, zero),
      nir_vec3(b, x1, y1, zero),
   };
   nir_def *texels[4];
   for (unsigned i = 0; i < 4; ++i) {
      texels[i] = nir_txf(b, coords[i],
                          .texture_deref = nir_build_deref_var(b, texture));
      nir_def_as_tex(texels[i])->backend_flags = AGX_TEXTURE_FLAG_NO_CLAMP;
   }

   if (key->fp16) {
      nir_def *fx = NULL, *ifx = NULL, *fy = NULL, *ify = NULL;
      nir_def *wx_zero = NULL, *wy_zero = NULL;
      if (!key->exact_2x2) {
         fx = nir_fmul_imm(b, nir_u2f32(b, wx), 1.0f / 256.0f);
         ifx = nir_fmul_imm(b, nir_u2f32(b, ix), 1.0f / 256.0f);
         fy = nir_fmul_imm(b, nir_u2f32(b, wy), 1.0f / 256.0f);
         ify = nir_fmul_imm(b, nir_u2f32(b, iy), 1.0f / 256.0f);
         wx_zero = nir_ieq_imm(b, wx, 0);
         wy_zero = nir_ieq_imm(b, wy, 0);
      }

      nir_def *h[4];
      for (unsigned c = 0; c < 4; ++c) {
         nir_def *t0 = nir_channel(b, texels[0], c);
         nir_def *t1 = nir_channel(b, texels[1], c);
         nir_def *t2 = nir_channel(b, texels[2], c);
         nir_def *t3 = nir_channel(b, texels[3], c);
         nir_def *avg;
         if (key->exact_2x2) {
            nir_def *sum =
               nir_fadd(b, nir_fadd(b, t0, t1), nir_fadd(b, t2, t3));
            avg = nir_fmul_imm(b, sum, 0.25f);
         } else {
            /* Guard zero-weight axes so 0.0 * Inf never manufactures a NaN. */
            nir_def *row0 = nir_bcsel(
               b, wx_zero, t0,
               nir_fadd(b, nir_fmul(b, t0, ifx), nir_fmul(b, t1, fx)));
            nir_def *row1 = nir_bcsel(
               b, wx_zero, t2,
               nir_fadd(b, nir_fmul(b, t2, ifx), nir_fmul(b, t3, fx)));
            avg = nir_bcsel(
               b, wy_zero, row0,
               nir_fadd(b, nir_fmul(b, row0, ify), nir_fmul(b, row1, fy)));
         }
         h[c] = nir_f2f16_rtne(b, avg);
      }

      return nir_vec2(b, nir_pack_32_2x16_split(b, h[0], h[1]),
                      nir_pack_32_2x16_split(b, h[2], h[3]));
   }

   nir_def *packed = NULL;
   for (unsigned c = 0; c < 4; ++c) {
      nir_def *out;
      if (key->exact_2x2) {
         out = hk_nir_mip_unorm8_2x2(b, texels, c);
      } else {
         nir_def *value = NULL;
         for (unsigned i = 0; i < 4; ++i) {
            nir_def *term =
               nir_imul(b, nir_channel(b, texels[i], c), weights[i]);
            value = value ? nir_iadd(b, value, term) : term;
         }

         /* Rounded to four fractional bits, then to the nearest code with
          * exact ties toward 128, as libagx_mipmap_unorm8x4_odd */
         nir_def *fixed4 = nir_ushr_imm(b, nir_iadd_imm(b, value, 2048), 12);
         out = nir_ushr_imm(b, fixed4, 4);
         nir_def *rem = nir_iand_imm(b, fixed4, 15);
         nir_def *up = nir_ior(b, nir_ugt_imm(b, rem, 8),
                               nir_iand(b, nir_ieq_imm(b, rem, 8),
                                        nir_ult_imm(b, out, 128)));
         out = nir_iadd(b, out, nir_b2i32(b, up));
      }

      nir_def *byte = nir_ishl_imm(b, out, 8 * c);
      packed = packed ? nir_ior(b, packed, byte) : byte;
   }

   return packed;
}

static nir_shader *
build_g17p_mip_shader(const struct hk_g17p_mip_key *key)
{
   assert(!(key->exact_2x2 && key->odd));
   assert(!key->pairs || key->exact_2x2);

   /* An exact 2x2 downsample is bound by the latency of its texture loads,
    * not by its stores or its launches. With pairs, each invocation produces
    * two horizontally adjacent texels, consecutive in Morton order: one
    * 8-byte store writes both, and the invocation has eight loads in flight
    * instead of four. A workgroup still covers one 16x16 tile.
    */
   const unsigned texels = key->pairs ? 2 : 1;

   nir_builder build =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "hk-g17p-mip");
   nir_builder *b = &build;
   b->shader->info.workgroup_size[0] = HK_G17P_MIP_WG_SIZE;
   b->shader->info.workgroup_size[1] = HK_G17P_MIP_WG_SIZE / texels;

   nir_variable *texture = nir_variable_create(
      b->shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, true,
                        key->fp16 ? GLSL_TYPE_FLOAT : GLSL_TYPE_UINT),
      "source");
   texture->data.descriptor_set = 0;
   texture->data.binding = 0;

   /* Lay the 16x16 texels of a workgroup out in Morton order, matching both
    * one 16x16 compression metadata tile and the GPU-tiled texel layout:
    * each 32-invocation subgroup covers an 8x4 block (128 contiguous bytes),
    * or an 8x8 block (256 bytes) with pairs, while 256-thread workgroups
    * allow up to 4 concurrent groups per core.
    */
   nir_def *lid = nir_load_local_invocation_id(b);
   nir_def *invocation =
      nir_ior(b, nir_channel(b, lid, 0),
              nir_ishl_imm(b, nir_channel(b, lid, 1), 4));
   /* The Morton index in the tile of the invocation's (first) texel */
   nir_def *index =
      key->pairs ? nir_ishl_imm(b, invocation, 1) : invocation;
   nir_def *wg = nir_load_workgroup_id(b);
   nir_def *wg_x = nir_channel(b, wg, 0);
   nir_def *wg_y = nir_channel(b, wg, 1);
   nir_def *x =
      nir_ior(b, nir_ishl_imm(b, wg_x, 4), hk_nir_compact_bits_8(b, index));
   nir_def *y = nir_ior(b, nir_ishl_imm(b, wg_y, 4),
                        hk_nir_compact_bits_8(b, nir_ushr_imm(b, index, 1)));
   nir_def *width = (!key->aligned_16 || key->odd) ? mip_push(b, width) : NULL;
   nir_def *height = !key->aligned_16 ? mip_push(b, height) : NULL;

   /* When dimensions are not multiples of 16, guard each axis in its own
    * non-flattened branch so each test lowers to a single AGX3B IF_ICMP
    * against the aligned push-constant uniform without materializing uniform
    * comparands into GPRs. */
   nir_if *x_if = NULL, *y_if = NULL;
   if (!key->aligned_16) {
      x_if = nir_push_if(b, nir_ult(b, x, width));
      x_if->control = nir_selection_control_dont_flatten;
      y_if = nir_push_if(b, nir_ult(b, y, height));
      y_if->control = nir_selection_control_dont_flatten;
   }

   {
      /* x is even with pairs: the second texel is the next column. */
      nir_def *packed[2];
      for (unsigned q = 0; q < texels; ++q) {
         packed[q] = hk_g17p_mip_texel(b, key, texture,
                                       q ? nir_ior_imm(b, x, 1) : x, y, width);
      }

      nir_def *element;
      if (key->tile_64x64) {
         /* A 16x16 workgroup is already Morton-ordered in index (bits 0..7);
          * its 2-bit position inside a 64x64 tile supplies Morton bits 8..11,
          * keeping tile and high Morton bits workgroup-uniform. */
         nir_def *tile = nir_iadd(
            b, nir_imul(b, nir_ushr_imm(b, wg_y, 2), mip_push(b, tiles_per_row)),
            nir_ushr_imm(b, wg_x, 2));
         nir_def *morton_hi = nir_ior(
            b,
            nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, wg_x, 1), 8),
                    nir_ishl_imm(b, nir_iand_imm(b, wg_y, 1), 9)),
            nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, wg_x, 2), 9),
                    nir_ishl_imm(b, nir_iand_imm(b, wg_y, 2), 10)));
         element = nir_ior(b, nir_ior(b, nir_ishl_imm(b, tile, 12), morton_hi),
                           index);
      } else {
         nir_def *tile_width_log2 = mip_push(b, tile_width_log2);
         nir_def *tile_height_log2 = mip_push(b, tile_height_log2);
         nir_def *tile_x_mask =
            nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), tile_width_log2), -1);
         nir_def *tile_y_mask =
            nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), tile_height_log2), -1);
         nir_def *tile = nir_iadd(
            b,
            nir_imul(b, nir_ushr(b, y, tile_height_log2),
                     mip_push(b, tiles_per_row)),
            nir_ushr(b, x, tile_width_log2));
         nir_def *morton = nir_ior(
            b, hk_nir_spread_bits(b, nir_iand(b, x, tile_x_mask)),
            nir_ishl_imm(b, hk_nir_spread_bits(b, nir_iand(b, y, tile_y_mask)),
                         1));
         element = nir_ior(
            b, nir_ishl(b, tile, nir_iadd(b, tile_width_log2, tile_height_log2)),
            morton);
      }

      nir_def *store_val;
      if (key->fp16) {
         if (key->pairs) {
            store_val = nir_vec4(b, nir_channel(b, packed[0], 0),
                                 nir_channel(b, packed[0], 1),
                                 nir_channel(b, packed[1], 0),
                                 nir_channel(b, packed[1], 1));
         } else {
            store_val = packed[0];
         }
      } else {
         store_val = nir_vec(b, packed, texels);
      }

      const unsigned elem_shift = key->fp16 ? 3 : 2;
      const unsigned elem_bytes = key->fp16 ? 8 : 4;
      nir_store_global(
         b, store_val,
         nir_iadd(b, mip_push(b, dst),
                  nir_ishl_imm(b, nir_u2u64(b, element), elem_shift)),
         .align_mul = elem_bytes * texels);
   }

   if (!key->aligned_16) {
      nir_pop_if(b, y_if);
      nir_pop_if(b, x_if);
   }

   if (key->metadata) {
      /* Each 16x16 workgroup maps 1:1 to metadata tile (wg_x, wg_y), so no
       * metadata grid bounds compare is needed and only subgroup 0 enters. */
      nir_if *meta_if = nir_push_if(b, nir_ieq_imm(b, index, 0));
      meta_if->control = nir_selection_control_dont_flatten;
      {
         nir_def *bits = mip_push(b, metadata_interleave_bits);
         nir_def *mask =
            nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), bits), -1);
         nir_def *major = nir_bcsel(
            b, nir_ine_imm(b, mip_push(b, metadata_major_is_x), 0), wg_x, wg_y);
         nir_def *meta_idx = nir_iadd(
            b,
            nir_ior(b, hk_nir_spread_bits(b, nir_iand(b, wg_x, mask)),
                    nir_ishl_imm(
                       b, hk_nir_spread_bits(b, nir_iand(b, wg_y, mask)), 1)),
            nir_ishl(b, nir_iand(b, major, nir_inot(b, mask)), bits));
         nir_def *mode = mip_push(b, uncompressed_mode);

         nir_store_global(b, nir_vec2(b, mode, mode),
                          nir_iadd(b, mip_push(b, metadata),
                                   nir_u2u64(b, nir_imul_imm(b, meta_idx, 8))),
                          .align_mul = 8);
      }
      nir_pop_if(b, meta_if);
   }

   return b->shader;
}

static VkResult
hk_g17p_mip_pipeline(struct hk_device *dev, const struct hk_g17p_mip_key *key,
                     VkPipelineLayout *layout_out, VkPipeline *pipeline_out)
{
   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(struct hk_g17p_mip_push),
   };
   static const char layout_key[] = "hk-g17p-mip-layout";

   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, &set_info, &push_range, layout_key,
      sizeof(layout_key), layout_out);
   if (unlikely(result != VK_SUCCESS))
      return result;

   VkPipeline cached = vk_meta_lookup_pipeline(&dev->meta, key, sizeof(*key));
   if (cached != VK_NULL_HANDLE) {
      *pipeline_out = cached;
      return VK_SUCCESS;
   }

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_g17p_mip_shader(key),
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_info,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *layout_out,
   };

   result = vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &info, key,
                                            sizeof(*key), pipeline_out);
   ralloc_free(nir_info.nir);
   return result;
}

/*
 * An exact 2x downsample into a compressed level of a HAL200 image, through
 * the compressed PBE.
 *
 * Each destination texel samples the centre of its 2x2 source block once with
 * a linear filter, at pixel coordinates (2x + 1, 2y + 1) where both weights
 * are exactly one half, and is written to the workgroup's imageblock as an
 * 8-bit UNORM pixel. Each workgroup fills one 32x32 tile, the compute
 * imageblock's tile, and writes it through the level's PBE in one block store.
 * A 16x16 workgroup covers the tile with four texels per invocation, at the
 * invocation's position and 16 texels right and down of it: the M4 Pro runs
 * a 32x32 workgroup of one texel per invocation at half the speed (1280x720
 * level about 76 us slower, gpubench transfer.ops mipchain). The PBE
 * converts, tiles and compresses the tile and writes its metadata, so the
 * level stays compressed for the next level's reads. Filter and conversion
 * are those of the render-pass blit, so the levels are bit-exact with it.
 */
#define HK_G17P_BLOCK_MIP_TILE 32
#define HK_G17P_BLOCK_MIP_WG   16

struct hk_g17p_block_mip_key {
   enum hk_meta_object_key_type key_type;
};

static nir_shader *
build_g17p_block_mip_shader(void)
{
   nir_builder build = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "hk-g17p-block-mip");
   nir_builder *b = &build;
   b->shader->info.workgroup_size[0] = HK_G17P_BLOCK_MIP_WG;
   b->shader->info.workgroup_size[1] = HK_G17P_BLOCK_MIP_WG;

   nir_variable *texture = nir_variable_create(
      b->shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "source");
   texture->data.descriptor_set = 0;
   texture->data.binding = 0;

   nir_variable *image = nir_variable_create(
      b->shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT), "dest");
   image->data.descriptor_set = 0;
   image->data.binding = 1;
   image->data.access = ACCESS_NON_READABLE;

   nir_def *lid = nir_trim_vector(b, nir_load_local_invocation_id(b), 2);
   nir_def *tile = nir_imul_imm(
      b, nir_trim_vector(b, nir_load_workgroup_id(b), 2), HK_G17P_BLOCK_MIP_TILE);
   nir_deref_instr *d = nir_build_deref_var(b, texture);

   /* The imageblock and the block store take the ISA format. */
   const enum pipe_format isa_format =
      ail_pixel_format[PIPE_FORMAT_R8G8B8A8_UNORM].renderable;
   for (unsigned y = 0; y < HK_G17P_BLOCK_MIP_TILE; y += HK_G17P_BLOCK_MIP_WG) {
      for (unsigned x = 0; x < HK_G17P_BLOCK_MIP_TILE; x += HK_G17P_BLOCK_MIP_WG) {
         nir_def *px = nir_iadd(b, lid, nir_imm_ivec2(b, x, y));
         nir_def *pos = nir_iadd(b, tile, px);
         nir_def *u = nir_u2f32(
            b, nir_ior_imm(b, nir_ishl_imm(b, nir_channel(b, pos, 0), 1), 1));
         nir_def *v = nir_u2f32(
            b, nir_ior_imm(b, nir_ishl_imm(b, nir_channel(b, pos, 1), 1), 1));
         nir_def *texel =
            nir_tex(b, nir_vec2(b, u, v), .lod = nir_imm_float(b, 0.0),
                    .texture_deref = d, .sampler_deref = d);
         nir_store_local_pixel_agx(b, texel, nir_imm_intN_t(b, 1, 16),
                                   nir_u2u16(b, px), .base = 0,
                                   .write_mask = 0xf, .format = isa_format,
                                   .explicit_coord = true);
      }
   }
   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP);

   /* The first invocation stores the tile at its origin. Texels past the
    * level's edge are clipped by the PBE. */
   nir_push_if(b, nir_ball(b, nir_ieq_imm(b, lid, 0)));
   {
      nir_image_deref_store_block_agx(
         b, &nir_build_deref_var(b, image)->def, nir_imm_int(b, 0), tile,
         .format = isa_format, .image_dim = GLSL_SAMPLER_DIM_2D,
         .image_array = false, .explicit_coord = true);
   }
   nir_pop_if(b, NULL);
   b->shader->info.cs.image_block_size_per_thread_agx =
      util_format_get_blocksize(PIPE_FORMAT_R8G8B8A8_UNORM);
   return b->shader;
}

static VkResult
hk_g17p_block_mip_pipeline(struct hk_device *dev, VkPipelineLayout *layout_out,
                           VkPipeline *pipeline_out, VkSampler *sampler_out)
{
   const struct hk_g17p_block_mip_key key = {
      .key_type = HK_META_OBJECT_KEY_G17P_BLOCK_MIP,
   };

   VkSampler sampler = vk_meta_lookup_sampler(&dev->meta, &key, sizeof(key));
   if (sampler == VK_NULL_HANDLE) {
      const VkSamplerCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
         .magFilter = VK_FILTER_LINEAR,
         .minFilter = VK_FILTER_LINEAR,
         .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
         .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .unnormalizedCoordinates = VK_TRUE,
      };
      VkResult result = vk_meta_create_sampler(&dev->vk, &dev->meta, &info,
                                               &key, sizeof(key), &sampler);
      if (result != VK_SUCCESS)
         return result;
   }
   *sampler_out = sampler;

   const VkDescriptorSetLayoutBinding bindings[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   };
   static const char layout_key[] = "hk-g17p-block-mip-layout";
   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, &set_info, NULL, layout_key, sizeof(layout_key),
      layout_out);
   if (result != VK_SUCCESS)
      return result;

   VkPipeline cached = vk_meta_lookup_pipeline(&dev->meta, &key, sizeof(key));
   if (cached != VK_NULL_HANDLE) {
      *pipeline_out = cached;
      return VK_SUCCESS;
   }

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_g17p_block_mip_shader(),
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_info,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *layout_out,
   };
   result = vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &info, &key,
                                            sizeof(key), pipeline_out);
   ralloc_free(nir_info.nir);
   return result;
}

/* One region of an exact 2x downsample into a compressed level, through the
 * compressed PBE (build_g17p_block_mip_shader()). Both views are RGBA8 UNORM:
 * a BGRA8 image's channels are filtered alike in either order. */
static void
hk_g17p_block_mip_region(struct hk_cmd_buffer *cmd, struct hk_image *src,
                         struct hk_image *dst, const VkBlitImageInfo2 *info,
                         const VkImageBlit2 *region)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkCommandBuffer handle = vk_command_buffer_to_handle(&cmd->vk);

   VkPipelineLayout layout;
   VkPipeline pipeline;
   VkSampler sampler;
   VkResult result =
      hk_g17p_block_mip_pipeline(dev, &layout, &pipeline, &sampler);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   VkImageView views[2];
   for (unsigned i = 0; i < 2; ++i) {
      const VkImageViewUsageCreateInfo usage = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
         .usage = i ? VK_IMAGE_USAGE_STORAGE_BIT : VK_IMAGE_USAGE_SAMPLED_BIT,
      };
      const VkImageSubresourceLayers *sub =
         i ? &region->dstSubresource : &region->srcSubresource;
      const VkImageViewCreateInfo view_info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
         .pNext = &usage,
         .image = hk_image_to_handle(i ? dst : src),
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = sub->mipLevel,
            .levelCount = 1,
            .baseArrayLayer = sub->baseArrayLayer,
            .layerCount = 1,
         },
      };
      result = vk_meta_create_image_view(&cmd->vk, &dev->meta, &view_info,
                                         &views[i]);
      if (unlikely(result != VK_SUCCESS)) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return;
      }
   }

   const VkDescriptorImageInfo src_info = {
      .sampler = sampler,
      .imageLayout = info->srcImageLayout,
      .imageView = views[0],
   };
   const VkDescriptorImageInfo dst_info = {
      .imageLayout = info->dstImageLayout,
      .imageView = views[1],
   };
   const VkWriteDescriptorSet writes[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .descriptorCount = 1,
         .pImageInfo = &src_info,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .descriptorCount = 1,
         .pImageInfo = &dst_info,
      },
   };
   disp->CmdBindPipeline(handle, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   disp->CmdPushDescriptorSetKHR(handle, VK_PIPELINE_BIND_POINT_COMPUTE,
                                 layout, 0, 2, writes);
   hk_meta_reserve_compute_attachment_pair(cmd,
                                           hk_image_base_address(src, 0),
                                           src->planes[0].layout.size_B,
                                           hk_image_base_address(dst, 0),
                                           dst->planes[0].layout.size_B);
   disp->CmdDispatch(
      handle,
      DIV_ROUND_UP((uint32_t)region->dstOffsets[1].x, HK_G17P_BLOCK_MIP_TILE),
      DIV_ROUND_UP((uint32_t)region->dstOffsets[1].y, HK_G17P_BLOCK_MIP_TILE),
      1);
   if (cmd->current_cs.cs) {
      hk_drm_attachment_set_add(&cmd->current_cs.cs->compute_attachments,
                                hk_image_base_address(src, 0),
                                src->planes[0].layout.size_B);
      hk_drm_attachment_set_add(&cmd->current_cs.cs->compute_attachments,
                                hk_image_base_address(dst, 0),
                                dst->planes[0].layout.size_B);
   }
   if (dst->g17p_storage_decomp) {
      hk_g17p_storage_cmd_mark_dirty(cmd, dst, region->dstSubresource.mipLevel,
                                     1, region->dstSubresource.baseArrayLayer,
                                     1);
   }
}

/*
 * Buffer-to-image upload into compressed HAL200/AGX3B 2D levels through the
 * workgroup imageblock and compressed PBE (imgwblk), replacing the per-level
 * graphics render pass.
 *
 * Each 256-thread workgroup fills one 32x32 imageblock tile (4 texels per
 * thread) and flushes it through a single compressed PBE block store on
 * invocation (0, 0). Two workgroup shapes are specialized:
 *
 *  - vec4 (8x32 workgroup): each invocation issues one 128-bit coalesced uvec4
 *    load (four contiguous horizontal texels, so each 32-lane warp fetches
 *    four full 128-byte cache lines in one instruction) using a 32-bit uvec4
 *    index folded into lddev's scaled addressing, followed by four explicit
 *    st_tile stores. Used whenever src, row_pitch_B, and width are 16-byte /
 *    4-texel aligned and the uvec4 index fits in 32 bits.
 *  - scalar (32x8 workgroup): fallback for 4-byte-aligned offsets, pitches, or
 *    widths not divisible by 4, or row pitches exceeding the 32-bit uvec4
 *    index. Each invocation issues four 32-bit loads eight rows apart (a
 *    32-lane warp reads one contiguous 128-byte row per load) before the first
 *    st_tile.
 *
 * Both shapes use bitwise integer storage views (R8G8B8A8_UINT with
 * AGX_FORMAT_I8 / lane_class 0, or R32_UINT with AGX_FORMAT_I32 / lane_class
 * 2), preserving bit patterns across UNORM, SNORM, SRGB, UINT, SINT, BGRA,
 * and FLOAT formats of the same compression class. Edge tiles past the level
 * boundary are clipped by the PBE while clamping buffer coordinates so loads
 * stay inside the source buffer.
 */
#define HK_G17P_BLOCK_UPLOAD_ROWS 4

struct hk_g17p_block_upload_key {
   enum hk_meta_object_key_type key_type;
   VkFormat view_format;
   uint8_t vec4;
   uint8_t exact_tile;
   uint8_t raw_tile_word;
   uint8_t pad;
};

struct hk_g17p_block_upload_push {
   uint64_t src;
   /* uvec4 stride (row_pitch_B >> 4) when key->vec4, byte pitch otherwise. */
   uint32_t row_stride;
   uint32_t dst_x0;
   uint32_t dst_y0;
   uint32_t width;
   uint32_t height;
   uint32_t pad;
};
static_assert(sizeof(struct hk_g17p_block_upload_push) == 32,
              "block upload push data must be tightly packed");

#define block_upload_push(b, field)                                            \
   nir_load_push_constant(                                                     \
      b, 1, sizeof(((struct hk_g17p_block_upload_push *)0)->field) * 8,        \
      nir_imm_int(b, offsetof(struct hk_g17p_block_upload_push, field)))

static void
hk_g17p_emit_block_upload_store(nir_builder *b, VkFormat view_format,
                                enum pipe_format isa_format, nir_def *word,
                                nir_def *coord, bool raw_tile_word)
{
   if (raw_tile_word) {
      /* On AGX2, storing one raw 32-bit tile word writes the exact 4 bytes of
       * either R8G8B8A8_UINT or R32_UINT into the imageblock slot with zero
       * byte-unpack ALU before the compressed PBE block store. */
      nir_store_local_pixel_agx(b, word, nir_imm_intN_t(b, 1, 16), coord,
                                .base = 0, .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
   } else if (view_format == VK_FORMAT_R8G8B8A8_UINT) {
      /* Unpacking the four bytes of one 32-bit word is folded back into the
       * word's two 16-bit halves by agx_pack_integer_8_word_agx3(), emitting
       * zero conversion ALU before st_tile.i8. */
      nir_def *bytes[4];
      for (unsigned c = 0; c < 4; ++c)
         bytes[c] = nir_u2u16(b, nir_extract_u8_imm(b, word, c));
      nir_store_local_pixel_agx(
         b, nir_vec(b, bytes, 4), nir_imm_intN_t(b, 1, 16), coord, .base = 0,
         .write_mask = 0xf, .format = isa_format, .explicit_coord = true);
   } else {
      assert(view_format == VK_FORMAT_R32_UINT);
      nir_store_local_pixel_agx(b, word, nir_imm_intN_t(b, 1, 16), coord,
                                .base = 0, .write_mask = 0x1,
                                .format = isa_format, .explicit_coord = true);
   }
}

static nir_shader *
build_g17p_block_upload_shader(const struct hk_g17p_block_upload_key *key)
{
   nir_builder build = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "hk-g17p-block-upload");
   nir_builder *b = &build;
   const enum pipe_format p_format = hk_format_to_pipe_format(key->view_format);
   const enum pipe_format isa_format = ail_pixel_format[p_format].renderable;
   assert(isa_format != PIPE_FORMAT_NONE);

   if (key->vec4) {
      b->shader->info.workgroup_size[0] = HK_G17P_BLOCK_MIP_TILE / 4;
      b->shader->info.workgroup_size[1] = HK_G17P_BLOCK_MIP_TILE;
   } else {
      b->shader->info.workgroup_size[0] = HK_G17P_BLOCK_MIP_TILE;
      b->shader->info.workgroup_size[1] =
         HK_G17P_BLOCK_MIP_TILE / HK_G17P_BLOCK_UPLOAD_ROWS;
   }

   nir_variable *image = nir_variable_create(
      b->shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT), "dest");
   image->data.descriptor_set = 0;
   image->data.binding = 0;
   image->data.image.format = p_format;
   image->data.access = ACCESS_NON_READABLE;

   nir_def *wg = nir_trim_vector(b, nir_load_workgroup_id(b), 2);
   nir_def *wg_x = nir_channel(b, wg, 0);
   nir_def *wg_y = nir_channel(b, wg, 1);
   nir_def *lid = nir_trim_vector(b, nir_load_local_invocation_id(b), 2);
   nir_def *lid_x = nir_channel(b, lid, 0);
   nir_def *lid_y = nir_channel(b, lid, 1);
   nir_def *lid16_x = nir_u2u16(b, lid_x);
   nir_def *lid16_y = nir_u2u16(b, lid_y);

   if (key->vec4) {
      nir_def *x_vec4 = nir_iadd(b, nir_ishl_imm(b, wg_x, 3), lid_x);
      nir_def *y = nir_iadd(b, nir_imul_imm(b, wg_y, 32), lid_y);
      if (!key->exact_tile) {
         nir_def *max_x_vec4 = nir_iadd_imm(
            b, nir_ushr_imm(b, block_upload_push(b, width), 2), -1);
         x_vec4 = nir_umin(b, x_vec4, max_x_vec4);
         y = nir_umin(b, y, nir_iadd_imm(b, block_upload_push(b, height), -1));
      }
      nir_def *idx_vec4 =
         nir_iadd(b, nir_imul(b, y, block_upload_push(b, row_stride)), x_vec4);
      nir_def *addr = nir_iadd(b, block_upload_push(b, src),
                               nir_ishl_imm(b, nir_u2u64(b, idx_vec4), 4));
      nir_def *v = nir_load_global(
         b, 4, 32, addr, .align_mul = 16,
         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

      nir_def *lx0 = nir_u2u16(b, nir_ishl_imm(b, lid_x, 2));
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *coord = nir_vec2(b, nir_ior_imm(b, lx0, i), lid16_y);
         hk_g17p_emit_block_upload_store(b, key->view_format, isa_format,
                                         nir_channel(b, v, i), coord,
                                         key->raw_tile_word);
      }
   } else {
      const unsigned rows = HK_G17P_BLOCK_UPLOAD_ROWS;
      const unsigned wg_h = HK_G17P_BLOCK_MIP_TILE / rows;
      nir_def *tile_x = nir_ishl_imm(b, wg_x, 5);
      nir_def *tile_y = nir_ishl_imm(b, wg_y, 5);
      nir_def *x = nir_iadd(b, tile_x, lid_x);
      if (!key->exact_tile)
         x = nir_umin(b, x, nir_iadd_imm(b, block_upload_push(b, width), -1));
      nir_def *src =
         nir_iadd(b, block_upload_push(b, src), nir_u2u64(b, nir_ishl_imm(b, x, 2)));

      /* Issue all four row loads before the first tile store so every
       * invocation keeps four reads in flight. */
      nir_def *words[HK_G17P_BLOCK_UPLOAD_ROWS];
      for (unsigned r = 0; r < rows; ++r) {
         nir_def *ly = nir_iadd_imm(b, lid_y, r * wg_h);
         nir_def *y = nir_iadd(b, tile_y, ly);
         if (!key->exact_tile) {
            y = nir_umin(b, y,
                         nir_iadd_imm(b, block_upload_push(b, height), -1));
         }
         nir_def *row_B =
            nir_umul_2x32_64(b, y, block_upload_push(b, row_stride));
         words[r] = nir_load_global(
            b, 1, 32, nir_iadd(b, src, row_B), .align_mul = 4,
            .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      }

      for (unsigned r = 0; r < rows; ++r) {
         nir_def *coord =
            nir_vec2(b, lid16_x, nir_iadd_imm(b, lid16_y, r * wg_h));
         hk_g17p_emit_block_upload_store(b, key->view_format, isa_format,
                                         words[r], coord, key->raw_tile_word);
      }
   }

   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP);

   nir_push_if(b, nir_ieq_imm(b, nir_ior(b, lid16_x, lid16_y), 0));
   {
      nir_def *origin = nir_vec2(
         b,
         nir_iadd(b, block_upload_push(b, dst_x0), nir_ishl_imm(b, wg_x, 5)),
         nir_iadd(b, block_upload_push(b, dst_y0), nir_ishl_imm(b, wg_y, 5)));
      nir_image_deref_store_block_agx(
         b, &nir_build_deref_var(b, image)->def, nir_imm_int(b, 0), origin,
         .format = isa_format, .image_dim = GLSL_SAMPLER_DIM_2D,
         .image_array = false, .explicit_coord = true);
   }
   nir_pop_if(b, NULL);
   b->shader->info.cs.image_block_size_per_thread_agx = 4;
   return b->shader;
}

static VkResult
hk_g17p_block_upload_pipeline(struct hk_device *dev,
                              const struct hk_g17p_block_upload_key *key,
                              VkPipelineLayout *layout_out,
                              VkPipeline *pipeline_out)
{
   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(struct hk_g17p_block_upload_push),
   };
   static const char layout_key[] = "hk-g17p-block-upload-layout";
   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, &set_info, &push_range, layout_key,
      sizeof(layout_key), layout_out);
   if (result != VK_SUCCESS)
      return result;

   VkPipeline cached = vk_meta_lookup_pipeline(&dev->meta, key, sizeof(*key));
   if (cached != VK_NULL_HANDLE) {
      *pipeline_out = cached;
      return VK_SUCCESS;
   }

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_g17p_block_upload_shader(key),
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_info,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *layout_out,
   };
   result = vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &info, key,
                                            sizeof(*key), pipeline_out);
   ralloc_free(nir_info.nir);
   return result;
}

static bool
hk_g17p_block_upload_supported(struct hk_device *dev,
                               const struct hk_buffer *buffer,
                               const struct hk_image *image,
                               const VkCopyBufferToImageInfo2 *info)
{
   if (!hk_g17p_block_mip_supported(dev->dev.chip) || info->regionCount == 0 ||
       !hk_g17p_transfer_dst_layout_supported(info->dstImageLayout) ||
       (image->g17p_storage_decomp &&
        p_atomic_read(&image->g17p_storage_demoted)) ||
       image->plane_count != 1 || image->vk.image_type != VK_IMAGE_TYPE_2D ||
       image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       vk_format_is_depth_or_stencil(image->vk.format) ||
       vk_format_is_block_compressed(image->vk.format))
      return false;

   if (hk_g17p_block_upload_view_format(image->vk.format) ==
       VK_FORMAT_UNDEFINED)
      return false;

   const struct ail_layout *layout = &image->planes[0].layout;
   if (layout->tiling != AIL_TILING_GPU || !layout->compressed ||
       layout->policy == AIL_LAYOUT_POLICY_M5)
      return false;

   const struct vk_physical_device *pdev = dev->vk.physical;
   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkBufferImageCopy2 *region = &info->pRegions[r];
      const uint32_t level = region->imageSubresource.mipLevel;
      if (region->imageSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          level >= image->vk.mip_levels ||
          !ail_is_level_logically_compressed(layout, level) ||
          region->imageOffset.z != 0 || region->imageExtent.depth != 1)
         return false;

      const uint32_t mip_w = u_minify(image->vk.extent.width, level);
      const uint32_t mip_h = u_minify(image->vk.extent.height, level);
      if (!hk_g17p_block_upload_region_aligned(
             mip_w, mip_h, region->imageOffset.x, region->imageOffset.y,
             region->imageExtent.width, region->imageExtent.height))
         return false;

      const uint32_t layers = vk_image_subresource_layer_count(
         &image->vk, &region->imageSubresource);
      if (!layers ||
          region->imageSubresource.baseArrayLayer >= image->vk.array_layers ||
          layers > image->vk.array_layers -
                      region->imageSubresource.baseArrayLayer)
         return false;

      uint32_t row_pitch_B;
      if ((region->bufferOffset & 3) ||
          !hk_g17p_block_upload_row_pitch(region->imageExtent.width,
                                          region->bufferRowLength,
                                          &row_pitch_B) ||
          (region->bufferImageHeight &&
           region->bufferImageHeight < region->imageExtent.height))
         return false;

      const uint32_t rows = region->bufferImageHeight
                               ? region->bufferImageHeight
                               : region->imageExtent.height;
      const uint64_t layer_B = (uint64_t)row_pitch_B * rows;
      if (layers > 1 && layer_B > (UINT64_MAX - region->bufferOffset) /
                                     (layers - 1))
         return false;

      const uint64_t last_slice_off =
         region->bufferOffset + (uint64_t)(layers - 1) * layer_B;
      const uint64_t slice_span =
         (uint64_t)(region->imageExtent.height - 1) * row_pitch_B +
         (uint64_t)region->imageExtent.width * 4;
      if (last_slice_off > buffer->vk.size ||
          slice_span > buffer->vk.size - last_slice_off)
         return false;

      if (DIV_ROUND_UP(region->imageExtent.width, HK_G17P_BLOCK_MIP_TILE) >
             pdev->properties.maxComputeWorkGroupCount[0] ||
          DIV_ROUND_UP(region->imageExtent.height, HK_G17P_BLOCK_MIP_TILE) >
             pdev->properties.maxComputeWorkGroupCount[1])
         return false;
   }
   return true;
}

static void
hk_g17p_block_upload(struct hk_cmd_buffer *cmd, struct hk_buffer *buffer,
                     struct hk_image *image,
                     const VkCopyBufferToImageInfo2 *info)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkCommandBuffer handle = vk_command_buffer_to_handle(&cmd->vk);
   const VkFormat view_format =
      hk_g17p_block_upload_view_format(image->vk.format);
   assert(view_format != VK_FORMAT_UNDEFINED);

   VkPipeline bound_pipeline = VK_NULL_HANDLE;
   VkPipelineLayout layout = VK_NULL_HANDLE;

   /* VUID-VkCopyBufferToImageInfo2-pRegions-12483 requires disjoint
    * destination locations. The 32x32 tile alignment (except at mip edges)
    * also keeps regions from sharing HAL200 16x16 compression blocks.
    */
   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkBufferImageCopy2 *region = &info->pRegions[r];
      const VkImageSubresourceLayers *sub = &region->imageSubresource;
      const uint32_t width = region->imageExtent.width;
      const uint32_t height = region->imageExtent.height;
      const uint32_t rows =
         region->bufferImageHeight ? region->bufferImageHeight : height;
      uint32_t row_pitch_B = 0;
      ASSERTED bool pitch_ok = hk_g17p_block_upload_row_pitch(
         width, region->bufferRowLength, &row_pitch_B);
      assert(pitch_ok && "hk_g17p_block_upload_supported() checked the pitch");
      const uint64_t layer_B = (uint64_t)row_pitch_B * rows;
      const uint32_t layers = vk_image_subresource_layer_count(&image->vk, sub);
      const bool exact_tile = (width & 31u) == 0 && (height & 31u) == 0;

      for (uint32_t l = 0; l < layers; ++l) {
         const uint64_t src_addr =
            hk_buffer_address_ro(buffer, region->bufferOffset + l * layer_B);
         const bool vec4 = hk_g17p_block_upload_use_vec4(
            src_addr, row_pitch_B, width, height);
         const struct hk_g17p_block_upload_key key = {
            .key_type = HK_META_OBJECT_KEY_G17P_BLOCK_UPLOAD,
            .view_format = view_format,
            .vec4 = vec4,
            .exact_tile = exact_tile,
            .raw_tile_word =
               agx_chip_isa_encoding(dev->dev.chip) == AGX_ISA_ENCODING_AGX2,
         };

         VkPipeline pipeline;
         VkResult result =
            hk_g17p_block_upload_pipeline(dev, &key, &layout, &pipeline);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }
         if (pipeline != bound_pipeline) {
            disp->CmdBindPipeline(handle, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  pipeline);
            bound_pipeline = pipeline;
         }

         const VkImageViewUsageCreateInfo usage = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            .usage = VK_IMAGE_USAGE_STORAGE_BIT,
         };
         const VkImageViewCreateInfo view_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
            .pNext = &usage,
            .image = hk_image_to_handle(image),
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = view_format,
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .baseMipLevel = sub->mipLevel,
               .levelCount = 1,
               .baseArrayLayer = sub->baseArrayLayer + l,
               .layerCount = 1,
            },
         };
         VkImageView view;
         result = vk_meta_create_image_view(&cmd->vk, &dev->meta, &view_info,
                                            &view);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }

         const VkDescriptorImageInfo dst_info = {
            .imageLayout = info->dstImageLayout,
            .imageView = view,
         };
         const VkWriteDescriptorSet write = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstBinding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .descriptorCount = 1,
            .pImageInfo = &dst_info,
         };
         const struct hk_g17p_block_upload_push push = {
            .src = src_addr,
            .row_stride = vec4 ? (row_pitch_B >> 4) : row_pitch_B,
            .dst_x0 = (uint32_t)region->imageOffset.x,
            .dst_y0 = (uint32_t)region->imageOffset.y,
            .width = width,
            .height = height,
         };
         disp->CmdPushDescriptorSetKHR(handle, VK_PIPELINE_BIND_POINT_COMPUTE,
                                       layout, 0, 1, &write);
         if (vk_command_buffer_has_error(&cmd->vk))
            return;

         disp->CmdPushConstants(handle, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                sizeof(push), &push);
         hk_meta_reserve_compute_attachment(cmd,
                                            hk_image_base_address(image, 0),
                                            image->planes[0].layout.size_B);
         disp->CmdDispatch(handle,
                           DIV_ROUND_UP(width, HK_G17P_BLOCK_MIP_TILE),
                           DIV_ROUND_UP(height, HK_G17P_BLOCK_MIP_TILE), 1);
         if (vk_command_buffer_has_error(&cmd->vk))
            return;
         hk_meta_record_compute_attachment(cmd,
                                           hk_image_base_address(image, 0),
                                           image->planes[0].layout.size_B);
         if (image->g17p_storage_decomp) {
            hk_g17p_storage_cmd_mark_dirty(cmd, image, sub->mipLevel, 1,
                                           sub->baseArrayLayer + l, 1);
         }
      }
   }
}

#undef block_upload_push

static void
hk_compressed_mip_blit(struct hk_cmd_buffer *cmd, struct hk_image *src,
                        struct hk_image *dst, const VkBlitImageInfo2 *info)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkCommandBuffer handle = vk_command_buffer_to_handle(&cmd->vk);
   const struct ail_layout *dst_layout = &dst->planes[0].layout;
   const bool fp16 = src->vk.format == VK_FORMAT_R16G16B16A16_SFLOAT;
   const VkFormat src_view_format =
      fp16 ? VK_FORMAT_R16G16B16A16_SFLOAT
           : hk_meta_compressed_copy_format(src->vk.format);

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageBlit2 *region = &info->pRegions[r];
      const uint32_t src_level = region->srcSubresource.mipLevel;
      const uint32_t dst_level = region->dstSubresource.mipLevel;
      const uint32_t layers =
         vk_image_subresource_layer_count(&src->vk, &region->srcSubresource);
      const uint32_t width = (uint32_t)region->dstOffsets[1].x;
      const uint32_t height = (uint32_t)region->dstOffsets[1].y;
      const uint32_t src_width = (uint32_t)region->srcOffsets[1].x;
      const uint32_t src_height = (uint32_t)region->srcOffsets[1].y;
      const bool odd = src_width == (uint64_t)width * 2 + 1 ||
                       src_height == (uint64_t)height * 2 + 1;
      const bool exact_2x2 = !odd && src_width == (uint64_t)width * 2 &&
                             src_height == (uint64_t)height * 2;
      const bool metadata =
         ail_is_level_logically_compressed(dst_layout, dst_level);

      /* An exact 2x UNORM8x4 level that stays compressed takes the compressed
       * PBE, where the PBE compresses it; the raw writes below leave it
       * uncompressed. */
      if (!fp16 && exact_2x2 && metadata &&
          hk_g17p_block_mip_supported(dev->dev.chip) &&
          !(dst->g17p_storage_decomp &&
            p_atomic_read(&dst->g17p_storage_demoted))) {
         for (uint32_t l = 0; l < layers; ++l) {
            VkImageBlit2 one = *region;
            one.srcSubresource.baseArrayLayer =
               region->srcSubresource.baseArrayLayer + l;
            one.srcSubresource.layerCount = 1;
            one.dstSubresource.baseArrayLayer =
               region->dstSubresource.baseArrayLayer + l;
            one.dstSubresource.layerCount = 1;
            hk_g17p_block_mip_region(cmd, src, dst, info, &one);
            if (vk_command_buffer_has_error(&cmd->vk))
               return;
         }
         continue;
      }

      const struct ail_tile dst_tile = dst_layout->tilesize_el[dst_level];
      struct hk_g17p_tile_address_config tiles;
      struct hk_g17p_metadata_grid grid = {0};
      if (!hk_g17p_tile_address_config_init(dst_layout->stride_el[dst_level],
                                            dst_tile.width_el,
                                            dst_tile.height_el, &tiles) ||
          (metadata &&
           !hk_g17p_metadata_grid_init(
              ail_metadata_width_tl((struct ail_layout *)dst_layout, dst_level),
              ail_metadata_height_tl((struct ail_layout *)dst_layout, dst_level),
              &grid))) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
         return;
      }

      const uint32_t groups_x = DIV_ROUND_UP(width, HK_G17P_MIP_WG_SIZE);
      const uint32_t groups_y = DIV_ROUND_UP(height, HK_G17P_MIP_WG_SIZE);
      assert(!metadata ||
             (groups_x == grid.width_tl && groups_y == grid.height_tl));
      const bool aligned_16 = groups_x * HK_G17P_MIP_WG_SIZE == width &&
                              groups_y * HK_G17P_MIP_WG_SIZE == height;
      const bool tile_64x64 =
         tiles.tile_width_log2 == 6 && tiles.tile_height_log2 == 6;
      /* A pair never straddles the right edge of an even-width level, and
       * tiles at least two texels wide keep it consecutive in memory. Pairs
       * are measured on HAL200 only; AGX2 keeps one texel per invocation. */
      const bool pairs =
         agx_chip_native_agx3(dev->dev.chip) &&
         exact_2x2 && width % 2 == 0 && tiles.tile_width_log2 >= 1;

      const struct hk_g17p_mip_key key = {
         .key_type = HK_META_OBJECT_KEY_G17P_MIP,
         .odd = odd,
         .exact_2x2 = exact_2x2,
         .metadata = metadata,
         .aligned_16 = aligned_16,
         .tile_64x64 = tile_64x64,
         .pairs = pairs,
         .fp16 = fp16,
      };
      VkPipelineLayout layout;
      VkPipeline pipeline;
      VkResult result = hk_g17p_mip_pipeline(dev, &key, &layout, &pipeline);
      if (unlikely(result != VK_SUCCESS)) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return;
      }

      struct hk_g17p_mip_push push = {
         .width = width,
         .height = height,
         .scale_x = src_width == width ? 1 : 2,
         .scale_y = src_height == height ? 1 : 2,
         .tiles_per_row = tiles.tiles_per_row,
         .tile_width_log2 = tiles.tile_width_log2,
         .tile_height_log2 = tiles.tile_height_log2,
      };

      if (metadata) {
         push.metadata_interleave_bits = grid.interleave_bits;
         push.metadata_major_is_x = grid.major_is_x;
         push.uncompressed_mode =
            (uint32_t)ail_tile_mode_uncompressed(dst_layout->format);
      }

      if (odd) {
         struct agx_ptr axis =
            hk_pool_alloc(cmd, (width + height) * sizeof(uint32_t), 4);
         if (unlikely(axis.cpu == NULL))
            return;

         uint32_t *entries = axis.cpu;
         ASSERTED const bool x_ok =
            hk_g17p_build_mip_axis(src_width, width, entries);
         ASSERTED const bool y_ok =
            hk_g17p_build_mip_axis(src_height, height, entries + width);
         assert(x_ok && y_ok);
         push.axis = axis.gpu;
      }

      for (uint32_t l = 0; l < layers; ++l) {
         const uint32_t src_layer = region->srcSubresource.baseArrayLayer + l;
         const uint32_t dst_layer = region->dstSubresource.baseArrayLayer + l;

         push.dst = hk_image_base_address(dst, 0) +
                    ail_get_layer_level_B(dst_layout, dst_layer, dst_level);
         if (metadata) {
            push.metadata = hk_image_base_address(dst, 0) +
                            dst_layout->metadata_offset_B +
                            (uint64_t)dst_layer *
                               dst_layout->compression_layer_stride_B +
                            dst_layout->level_offsets_compressed_B[dst_level];
         }

         VkImageView src_view;
         const VkImageViewUsageCreateInfo src_view_usage = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
         };
         const VkImageViewCreateInfo src_view_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
            .pNext = &src_view_usage,
            .image = hk_image_to_handle(src),
            .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            .format = src_view_format,
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .baseMipLevel = src_level,
               .levelCount = 1,
               .baseArrayLayer = src_layer,
               .layerCount = 1,
            },
         };
         result = vk_meta_create_image_view(&cmd->vk, &dev->meta,
                                            &src_view_info, &src_view);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }

         const VkDescriptorImageInfo src_info = {
            .imageLayout = info->srcImageLayout,
            .imageView = src_view,
         };
         const VkWriteDescriptorSet write = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstBinding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .descriptorCount = 1,
            .pImageInfo = &src_info,
         };

         disp->CmdBindPipeline(handle, VK_PIPELINE_BIND_POINT_COMPUTE,
                               pipeline);
         disp->CmdPushDescriptorSetKHR(handle, VK_PIPELINE_BIND_POINT_COMPUTE,
                                       layout, 0, 1, &write);
         disp->CmdPushConstants(handle, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                sizeof(push), &push);

         hk_meta_reserve_compute_attachment_pair(cmd,
                                                 hk_image_base_address(src, 0),
                                                 src->planes[0].layout.size_B,
                                                 hk_image_base_address(dst, 0),
                                                 dst->planes[0].layout.size_B);
         disp->CmdDispatch(handle, groups_x, groups_y, 1);
         if (cmd->current_cs.cs) {
            hk_drm_attachment_set_add(&cmd->current_cs.cs->compute_attachments,
                                      hk_image_base_address(src, 0),
                                      src->planes[0].layout.size_B);
            hk_drm_attachment_set_add(&cmd->current_cs.cs->compute_attachments,
                                      hk_image_base_address(dst, 0),
                                      dst->planes[0].layout.size_B);
         }
         if (dst->g17p_storage_decomp && metadata &&
             region->dstOffsets[0].x == 0 && region->dstOffsets[0].y == 0 &&
             width == u_minify(dst->vk.extent.width, dst_level) &&
             height == u_minify(dst->vk.extent.height, dst_level)) {
            hk_g17p_storage_cmd_mark_clean(cmd, dst, dst_level, 1, dst_layer,
                                           1);
         }
      }
   }
}

/*
 * HAL300 Gen10 compute mipmap blit via compressed storage PBE.
 *
 * Gen10 storage PBE descriptors write compressed tiles and maintain
 * compression metadata directly from compute, so linear UNORM8 mipmap
 * downsamples of both compressed and plain GPU-tiled images execute in a
 * single CDM stream instead of one graphics render pass per mip level.
 */
#define HK_GEN10_MIP_WG_SIZE 16

static bool
hk_agx3_gen10_mip_blit_supported(const struct hk_device *dev,
                                 const struct hk_image *src,
                                 const struct hk_image *dst,
                                 const VkBlitImageInfo2 *info)
{
   /* Admission follows the descriptor and storage path. An ISA check
    * for AGX3B/C misses AGX3D, which uses the same Gen10 PBE. */
   if (!agx_chip_hal300_path(dev->dev.chip) ||
       !hk_chip_supports_compressed_storage_pbe(dev->dev.chip) ||
       info->regionCount == 0 ||
       src->planes[0].sparse_map || dst->planes[0].sparse_map ||
       (src->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) ||
       (dst->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT))
      return false;

   if (src != dst &&
       (__atomic_load_n(&src->has_va_alias, __ATOMIC_SEQ_CST) != 0 ||
        __atomic_load_n(&dst->has_va_alias, __ATOMIC_SEQ_CST) != 0))
      return false;

   const struct ail_layout *dst_layout = &dst->planes[0].layout;
   if (dst_layout->compressed) {
      const uint64_t dst_base = hk_image_base_address(dst, 0);
      if (!dst_base || (dst_base & 0x3fu) != 0 ||
          ((dst_base + dst_layout->metadata_offset_B) & 0xfu) != 0 ||
          (dst->vk.array_layers > 1 &&
           (!dst_layout->layer_stride_B ||
            (dst_layout->layer_stride_B & 0x3fu) != 0 ||
            !dst_layout->compression_layer_stride_B ||
            (dst_layout->compression_layer_stride_B & 0xfu) != 0)))
         return false;
   }

   const uint32_t max_gx =
      dev->vk.physical->properties.maxComputeWorkGroupCount[0];
   const uint32_t max_gy =
      dev->vk.physical->properties.maxComputeWorkGroupCount[1];
   if (!max_gx || !max_gy)
      return false;

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageBlit2 *region = &info->pRegions[r];
      if (!hk_g17p_compute_blit_region_supported(dev->dev.chip, src, dst,
                                                 region, info->filter, true))
         return false;
      if (region->srcSubresource.mipLevel >= src->vk.mip_levels ||
          region->dstSubresource.mipLevel >= dst->vk.mip_levels)
         return false;

      const uint32_t width = (uint32_t)region->dstOffsets[1].x;
      const uint32_t height = (uint32_t)region->dstOffsets[1].y;
      if (DIV_ROUND_UP(width, HK_GEN10_MIP_WG_SIZE) > max_gx ||
          DIV_ROUND_UP(height, HK_GEN10_MIP_WG_SIZE) > max_gy)
         return false;

      if (src == dst) {
         const uint32_t dl = region->dstSubresource.mipLevel;
         const uint32_t db = region->dstSubresource.baseArrayLayer;
         const uint32_t dc =
            vk_image_subresource_layer_count(&dst->vk, &region->dstSubresource);
         for (uint32_t s = 0; s < info->regionCount; ++s) {
            const VkImageBlit2 *sr = &info->pRegions[s];
            if (sr->srcSubresource.mipLevel != dl)
               continue;
            const uint32_t sb = sr->srcSubresource.baseArrayLayer;
            const uint32_t sc =
               vk_image_subresource_layer_count(&src->vk, &sr->srcSubresource);
            if (sb < db + dc && db < sb + sc)
               return false;
         }
      }
   }
   return true;
}

struct hk_agx3_gen10_mip_key {
   enum hk_meta_object_key_type key_type;
   enum {
      HK_GEN10_MIP_EVEN,
      HK_GEN10_MIP_ODD,
      HK_GEN10_MIP_FULL_2X2,
   } mode;
};

struct hk_agx3_gen10_mip_push {
   uint64_t axis;
   uint32_t width;
   uint32_t height;
   uint32_t scale_x;
   uint32_t scale_y;
};
static_assert(sizeof(struct hk_agx3_gen10_mip_push) == 24,
              "AGX3 Gen10 mip push data must be tightly packed");

#define gen10_mip_push(b, field)                                               \
   nir_load_push_constant(                                                     \
      b, 1, sizeof(((struct hk_agx3_gen10_mip_push *)0)->field) * 8,           \
      nir_imm_int(b, offsetof(struct hk_agx3_gen10_mip_push, field)))

static nir_shader *
build_agx3_gen10_mip_shader(const struct hk_agx3_gen10_mip_key *key)
{
   nir_builder build = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "hk-agx3-gen10-mip");
   nir_builder *b = &build;
   const unsigned wg_dim = HK_GEN10_MIP_WG_SIZE;
   const bool full_2x2 = key->mode == HK_GEN10_MIP_FULL_2X2;
   b->shader->info.workgroup_size[0] = wg_dim;
   b->shader->info.workgroup_size[1] = wg_dim;

   nir_variable *texture = nir_variable_create(
      b->shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, true, GLSL_TYPE_UINT),
      "source");
   texture->data.descriptor_set = 0;
   texture->data.binding = 0;

   nir_variable *dst_img = nir_variable_create(
      b->shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT), "dest");
   dst_img->data.descriptor_set = 0;
   dst_img->data.binding = 1;
   dst_img->data.image.format = PIPE_FORMAT_R8G8B8A8_UINT;
   dst_img->data.access = ACCESS_NON_READABLE;

   /* Map the 16x16 workgroup in Morton order so each 32-thread subgroup writes
    * a contiguous 8x4 tile and matches the 16x16 compression block grid. */
   nir_def *lid = nir_load_local_invocation_id(b);
   nir_def *index = nir_iadd(b, nir_channel(b, lid, 0),
                             nir_imul_imm(b, nir_channel(b, lid, 1), wg_dim));
   nir_def *wg = nir_load_workgroup_id(b);
   nir_def *x = nir_iadd(b, nir_imul_imm(b, nir_channel(b, wg, 0), wg_dim),
                         hk_nir_compact_bits_8(b, index));
   nir_def *y = nir_iadd(b, nir_imul_imm(b, nir_channel(b, wg, 1), wg_dim),
                         hk_nir_compact_bits_8(b, nir_ushr_imm(b, index, 1)));
   nir_def *width = full_2x2 ? NULL : gen10_mip_push(b, width);
   if (!full_2x2) {
      nir_def *height = gen10_mip_push(b, height);
      nir_push_if(b, nir_iand(b, nir_ult(b, x, width), nir_ult(b, y, height)));
   }
   {
      nir_def *x0, *y0, *wx, *wy;
      if (full_2x2) {
         x0 = nir_ishl_imm(b, x, 1);
         y0 = nir_ishl_imm(b, y, 1);
         wx = wy = nir_imm_int(b, 128);
      } else if (key->mode == HK_GEN10_MIP_ODD) {
         nir_def *axis = gen10_mip_push(b, axis);
         nir_def *x_entry = nir_load_global(
            b, 1, 32, nir_iadd(b, axis, nir_u2u64(b, nir_imul_imm(b, x, 4))),
            .align_mul = 4);
         nir_def *y_entry = nir_load_global(
            b, 1, 32,
            nir_iadd(b, axis,
                     nir_u2u64(b, nir_imul_imm(b, nir_iadd(b, width, y), 4))),
            .align_mul = 4);
         x0 = nir_iand_imm(b, x_entry, 0xffff);
         y0 = nir_iand_imm(b, y_entry, 0xffff);
         wx = nir_iand_imm(b, nir_ushr_imm(b, x_entry, 16), 0xff);
         wy = nir_iand_imm(b, nir_ushr_imm(b, y_entry, 16), 0xff);
      } else {
         nir_def *scale_x = gen10_mip_push(b, scale_x);
         nir_def *scale_y = gen10_mip_push(b, scale_y);
         x0 = nir_imul(b, x, scale_x);
         y0 = nir_imul(b, y, scale_y);
         wx = nir_ishl_imm(b, nir_iadd_imm(b, scale_x, -1), 7);
         wy = nir_ishl_imm(b, nir_iadd_imm(b, scale_y, -1), 7);
      }

      nir_def *x1 = nir_iadd(b, x0, nir_b2i32(b, nir_ine_imm(b, wx, 0)));
      nir_def *y1 = nir_iadd(b, y0, nir_b2i32(b, nir_ine_imm(b, wy, 0)));
      nir_def *ix = nir_isub(b, nir_imm_int(b, 256), wx);
      nir_def *iy = nir_isub(b, nir_imm_int(b, 256), wy);

      nir_def *zero = nir_imm_int(b, 0);
      nir_def *coords[4] = {
         nir_vec3(b, x0, y0, zero),
         nir_vec3(b, x1, y0, zero),
         nir_vec3(b, x0, y1, zero),
         nir_vec3(b, x1, y1, zero),
      };
      nir_def *weights[4] = {
         nir_imul(b, ix, iy),
         nir_imul(b, wx, iy),
         nir_imul(b, ix, wy),
         nir_imul(b, wx, wy),
      };
      nir_def *texels[4];
      for (unsigned i = 0; i < 4; ++i) {
         texels[i] = nir_txf(b, coords[i],
                             .texture_deref = nir_build_deref_var(b, texture));
         nir_def_as_tex(texels[i])->backend_flags = AGX_TEXTURE_FLAG_NO_CLAMP;
      }

      nir_def *chans[4];
      for (unsigned c = 0; c < 4; ++c) {
         if (full_2x2) {
            chans[c] = hk_nir_mip_unorm8_2x2(b, texels, c);
            continue;
         }

         nir_def *value = NULL;
         for (unsigned i = 0; i < 4; ++i) {
            nir_def *term =
               nir_imul(b, nir_channel(b, texels[i], c), weights[i]);
            value = value ? nir_iadd(b, value, term) : term;
         }

         nir_def *fixed4 = nir_ushr_imm(b, nir_iadd_imm(b, value, 2048), 12);
         nir_def *out = nir_ushr_imm(b, fixed4, 4);
         nir_def *rem = nir_iand_imm(b, fixed4, 15);
         nir_def *up = nir_ior(b, nir_ugt_imm(b, rem, 8),
                               nir_iand(b, nir_ieq_imm(b, rem, 8),
                                        nir_ult_imm(b, out, 128)));
         chans[c] = nir_iadd(b, out, nir_b2i32(b, up));
      }

      nir_image_deref_store(
         b, &nir_build_deref_var(b, dst_img)->def,
         nir_vec4(b, x, y, zero, zero), zero,
         nir_vec4(b, chans[0], chans[1], chans[2], chans[3]), zero,
         .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = false,
         .format = PIPE_FORMAT_R8G8B8A8_UINT, .src_type = nir_type_uint32);
   }
   if (!full_2x2)
      nir_pop_if(b, NULL);

   return b->shader;
}

static VkResult
hk_agx3_gen10_mip_pipeline(struct hk_device *dev,
                           const struct hk_agx3_gen10_mip_key *key,
                           VkPipelineLayout *layout_out,
                           VkPipeline *pipeline_out)
{
   const VkDescriptorSetLayoutBinding bindings[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   };
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(struct hk_agx3_gen10_mip_push),
   };
   static const char layout_key[] = "hk-agx3-gen10-mip-layout";

   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, &set_info, &push_range, layout_key,
      sizeof(layout_key), layout_out);
   if (unlikely(result != VK_SUCCESS))
      return result;

   VkPipeline cached = vk_meta_lookup_pipeline(&dev->meta, key, sizeof(*key));
   if (cached != VK_NULL_HANDLE) {
      *pipeline_out = cached;
      return VK_SUCCESS;
   }

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_agx3_gen10_mip_shader(key),
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_info,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *layout_out,
   };

   result = vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &info, key,
                                            sizeof(*key), pipeline_out);
   ralloc_free(nir_info.nir);
   return result;
}

static void
hk_agx3_gen10_mip_blit(struct hk_cmd_buffer *cmd, struct hk_image *src,
                       struct hk_image *dst, const VkBlitImageInfo2 *info)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkCommandBuffer handle = vk_command_buffer_to_handle(&cmd->vk);

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageBlit2 *region = &info->pRegions[r];
      const uint32_t src_level = region->srcSubresource.mipLevel;
      const uint32_t dst_level = region->dstSubresource.mipLevel;
      const uint32_t width = (uint32_t)region->dstOffsets[1].x;
      const uint32_t height = (uint32_t)region->dstOffsets[1].y;
      const uint32_t src_width = (uint32_t)region->srcOffsets[1].x;
      const uint32_t src_height = (uint32_t)region->srcOffsets[1].y;
      const bool odd = src_width == (uint64_t)width * 2 + 1 ||
                       src_height == (uint64_t)height * 2 + 1;

      /* Every lane has four in-bounds taps of equal weight only for
       * complete workgroups with both dimensions exactly halved.
       */
      const bool full_2x2 = src_width == 2 * width && src_height == 2 * height &&
                            width % HK_GEN10_MIP_WG_SIZE == 0 &&
                            height % HK_GEN10_MIP_WG_SIZE == 0;
      const struct hk_agx3_gen10_mip_key key = {
         .key_type = HK_META_OBJECT_KEY_AGX3_GEN10_MIP,
         .mode = full_2x2 ? HK_GEN10_MIP_FULL_2X2
                          : (odd ? HK_GEN10_MIP_ODD : HK_GEN10_MIP_EVEN),
      };
      VkPipelineLayout layout;
      VkPipeline pipeline;
      VkResult result =
         hk_agx3_gen10_mip_pipeline(dev, &key, &layout, &pipeline);
      if (unlikely(result != VK_SUCCESS)) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return;
      }

      struct hk_agx3_gen10_mip_push push = {
         .width = width,
         .height = height,
         .scale_x = src_width == width ? 1 : 2,
         .scale_y = src_height == height ? 1 : 2,
      };
      if (odd) {
         struct agx_ptr axis =
            hk_pool_alloc(cmd, (width + height) * sizeof(uint32_t), 4);
         if (unlikely(axis.cpu == NULL))
            return;

         uint32_t *entries = axis.cpu;
         ASSERTED const bool x_ok =
            hk_g17p_build_mip_axis(src_width, width, entries);
         ASSERTED const bool y_ok =
            hk_g17p_build_mip_axis(src_height, height, entries + width);
         assert(x_ok && y_ok);
         push.axis = axis.gpu;
      }

      const uint32_t layers =
         vk_image_subresource_layer_count(&src->vk, &region->srcSubresource);
      if (dst->planes[0].layout.compressed && r > 0) {
         const uint32_t db = region->dstSubresource.baseArrayLayer;
         bool same_dst = false;
         for (uint32_t p = 0; p < r; ++p) {
            const VkImageBlit2 *pr = &info->pRegions[p];
            if (pr->dstSubresource.mipLevel != dst_level)
               continue;
            const uint32_t pb = pr->dstSubresource.baseArrayLayer;
            const uint32_t pc =
               vk_image_subresource_layer_count(&dst->vk, &pr->dstSubresource);
            if (pb < db + layers && db < pb + pc) {
               same_dst = true;
               break;
            }
         }
         if (same_dst) {
            const VkMemoryBarrier2 barrier = {
               .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
               .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
               .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
               .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
               .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            };
            const VkDependencyInfo dep = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .memoryBarrierCount = 1,
               .pMemoryBarriers = &barrier,
            };
            disp->CmdPipelineBarrier2(handle, &dep);
         }
      }

      for (uint32_t l = 0; l < layers; ++l) {
         const uint32_t src_layer = region->srcSubresource.baseArrayLayer + l;
         const uint32_t dst_layer = region->dstSubresource.baseArrayLayer + l;

         VkImageView src_view, dst_view;
         const VkImageViewUsageCreateInfo src_view_usage = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
         };
         const VkImageViewCreateInfo src_view_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
            .pNext = &src_view_usage,
            .image = hk_image_to_handle(src),
            .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            .format = hk_meta_compressed_copy_format(src->vk.format),
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .baseMipLevel = src_level,
               .levelCount = 1,
               .baseArrayLayer = src_layer,
               .layerCount = 1,
            },
         };
         result = vk_meta_create_image_view(&cmd->vk, &dev->meta,
                                            &src_view_info, &src_view);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }

         const VkImageViewUsageCreateInfo dst_view_usage = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            .usage = VK_IMAGE_USAGE_STORAGE_BIT,
         };
         const VkImageViewCreateInfo dst_view_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
            .pNext = &dst_view_usage,
            .image = hk_image_to_handle(dst),
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = hk_meta_compressed_copy_format(dst->vk.format),
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .baseMipLevel = dst_level,
               .levelCount = 1,
               .baseArrayLayer = dst_layer,
               .layerCount = 1,
            },
         };
         result = vk_meta_create_image_view(&cmd->vk, &dev->meta,
                                            &dst_view_info, &dst_view);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }

         const VkDescriptorImageInfo src_info = {
            .imageLayout = info->srcImageLayout,
            .imageView = src_view,
         };
         const VkDescriptorImageInfo dst_info = {
            .imageLayout = info->dstImageLayout,
            .imageView = dst_view,
         };
         const VkWriteDescriptorSet writes[2] = {
            {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstBinding = 0,
               .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
               .descriptorCount = 1,
               .pImageInfo = &src_info,
            },
            {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstBinding = 1,
               .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
               .descriptorCount = 1,
               .pImageInfo = &dst_info,
            },
         };

         disp->CmdBindPipeline(handle, VK_PIPELINE_BIND_POINT_COMPUTE,
                               pipeline);
         disp->CmdPushDescriptorSetKHR(handle, VK_PIPELINE_BIND_POINT_COMPUTE,
                                       layout, 0, ARRAY_SIZE(writes), writes);
         if (!full_2x2)
            disp->CmdPushConstants(handle, layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(push), &push);
         hk_meta_reserve_compute_attachment_pair(cmd,
                                                 hk_image_base_address(src, 0),
                                                 src->planes[0].layout.size_B,
                                                 hk_image_base_address(dst, 0),
                                                 dst->planes[0].layout.size_B);
         disp->CmdDispatch(handle, DIV_ROUND_UP(width, HK_GEN10_MIP_WG_SIZE),
                           DIV_ROUND_UP(height, HK_GEN10_MIP_WG_SIZE), 1);

         if (cmd->current_cs.cs) {
            hk_drm_attachment_set_add(&cmd->current_cs.cs->compute_attachments,
                                      hk_image_base_address(src, 0),
                                      src->planes[0].layout.size_B);
            hk_drm_attachment_set_add(&cmd->current_cs.cs->compute_attachments,
                                      hk_image_base_address(dst, 0),
                                      dst->planes[0].layout.size_B);
         }
      }
   }
}

/* Disjoint transfer/meta compute launches omit trailing strong flushes and
 * overlap with adjacent independent launches whenever the chip supports
 * recorded CDM flushes and overlap/deferred barriers. */
static inline enum agx_barrier
hk_meta_overlap_barrier(const struct hk_device *dev)
{
   const enum agx_chip chip = dev->dev.chip;
   const bool can_overlap =
      agx_chip_command_stream_generation(chip) == AGX_CS_GENERATION_AGX2 ||
      agx_chip_elide_app_dispatch_barrier(chip);
   return (can_overlap && hk_cdm_flush_recorded(dev) &&
           !HK_PERF(dev, FULLCDMBARRIER))
             ? AGX_BARRIER_OVERLAP
             : AGX_BARRIER_ALL;
}

/* Byte size of a single layer at one mip level for overlap tracking. */
static inline uint64_t
hk_meta_level_size_B(const struct ail_layout *layout, unsigned level)
{
   if (layout->tiling == AIL_TILING_LINEAR)
      return layout->layer_stride_B ? layout->layer_stride_B : layout->size_B;
   if (level + 1 < ARRAY_SIZE(layout->level_offsets_B) &&
       layout->level_offsets_B[level + 1] > layout->level_offsets_B[level])
      return layout->level_offsets_B[level + 1] -
             layout->level_offsets_B[level];
   return layout->size_B > layout->level_offsets_B[level]
             ? layout->size_B - layout->level_offsets_B[level]
             : layout->size_B;
}

static void
hk_g17p_compute_blit(struct hk_cmd_buffer *cmd, struct hk_image *src,
                     struct hk_image *dst, const VkBlitImageInfo2 *info)
{
   /* Uncompressed R16G16B16A16_SFLOAT shares the G17P compute mip pipeline
    * (with metadata = false) rather than the 4-byte UNORM8x4 libagx kernels. */
   if (src->vk.format == VK_FORMAT_R16G16B16A16_SFLOAT) {
      hk_compressed_mip_blit(cmd, src, dst, info);
      return;
   }

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct ail_layout *src_layout = &src->planes[0].layout;
   const struct ail_layout *dst_layout = &dst->planes[0].layout;
   const enum agx_barrier barrier = hk_meta_overlap_barrier(dev);
   const uint64_t src_base = hk_image_base_address(src, 0);
   const uint64_t dst_base = hk_image_base_address(dst, 0);
   const bool was_global_store = cmd->state.xfer_global_store_recording;
   cmd->state.xfer_global_store_recording = true;

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageBlit2 *region = &info->pRegions[r];
      const uint32_t src_level = region->srcSubresource.mipLevel;
      const uint32_t dst_level = region->dstSubresource.mipLevel;
      const uint32_t layers =
         vk_image_subresource_layer_count(&src->vk, &region->srcSubresource);
      const uint32_t width =
         (uint32_t)(region->dstOffsets[1].x - region->dstOffsets[0].x);
      const uint32_t height =
         (uint32_t)(region->dstOffsets[1].y - region->dstOffsets[0].y);
      const uint32_t src_width = (uint32_t)region->srcOffsets[1].x;
      const uint32_t src_height = (uint32_t)region->srcOffsets[1].y;
      const struct ail_tile src_tile = src_layout->tilesize_el[src_level];
      const struct ail_tile dst_tile = dst_layout->tilesize_el[dst_level];
      struct hk_g17p_tile_address_config src_tile_config;
      struct hk_g17p_tile_address_config dst_tile_config;
      if (!hk_g17p_tile_address_config_init(
             src_layout->stride_el[src_level], src_tile.width_el,
             src_tile.height_el, &src_tile_config) ||
          !hk_g17p_tile_address_config_init(
             dst_layout->stride_el[dst_level], dst_tile.width_el,
             dst_tile.height_el, &dst_tile_config)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
         goto out;
      }
      const bool odd = src_width == (uint64_t)width * 2 + 1 ||
                       src_height == (uint64_t)height * 2 + 1;
      uint64_t axis_gpu = 0;

      if (odd) {
         struct agx_ptr axis =
            hk_pool_alloc(cmd, (width + height) * sizeof(uint32_t), 4);
         if (unlikely(axis.cpu == NULL))
            goto out;

         uint32_t *entries = axis.cpu;
         const bool x_ok =
            hk_g17p_build_mip_axis(src_width, width, entries);
         const bool y_ok =
            hk_g17p_build_mip_axis(src_height, height, entries + width);
         assert(x_ok && y_ok);
         axis_gpu = axis.gpu;
      }

      const uint64_t src_level_size_B =
         hk_meta_level_size_B(src_layout, src_level);
      const uint64_t dst_level_size_B =
         hk_meta_level_size_B(dst_layout, dst_level);

      for (uint32_t l = 0; l < layers; ++l) {
         const uint32_t src_layer = region->srcSubresource.baseArrayLayer + l;
         const uint32_t dst_layer = region->dstSubresource.baseArrayLayer + l;
         const uint64_t src_addr =
            src_base + ail_get_layer_level_B(src_layout, src_layer, src_level);
         const uint64_t dst_addr =
            dst_base + ail_get_layer_level_B(dst_layout, dst_layer, dst_level);

         hk_meta_reserve_compute_attachment_pair(
            cmd, src_base, src->planes[0].layout.size_B,
            dst_base, dst->planes[0].layout.size_B);

         const bool track_overlap =
            barrier == AGX_BARRIER_OVERLAP &&
            src_level_size_B <= UINT64_MAX - src_addr &&
            dst_level_size_B <= UINT64_MAX - dst_addr;
         const enum agx_barrier launch_barrier =
            track_overlap ? barrier : AGX_BARRIER_ALL;
         bool was_overlap = false;
         if (track_overlap) {
            was_overlap = hk_xfer_overlap_begin(
               cmd, &(struct hk_xfer_range){src_addr,
                                            src_addr + src_level_size_B,
                                            dst_addr,
                                            dst_addr + dst_level_size_B});
         }

         if (odd) {
            const struct libagx_mipmap_unorm8x4_odd_args args = {
               .dest = dst_addr,
               .src = src_addr,
               .axis = axis_gpu,
               .dest_width_px = width,
               .dest_height_px = height,
               .dest_tiles_per_row = dst_tile_config.tiles_per_row,
               .src_tiles_per_row = src_tile_config.tiles_per_row,
               .dest_tile_width_log2 = dst_tile_config.tile_width_log2,
               .dest_tile_height_log2 = dst_tile_config.tile_height_log2,
               .src_tile_width_log2 = src_tile_config.tile_width_log2,
               .src_tile_height_log2 = src_tile_config.tile_height_log2,
            };

            libagx_mipmap_unorm8x4_odd_struct(
               cmd, agx_2d(width, height), launch_barrier, args);
         } else {
            const struct libagx_mipmap_unorm8x4_args args = {
               .dest = dst_addr,
               .src = src_addr,
               .dest_width_px = width,
               .dest_height_px = height,
               .src_scale_x = src_width == width ? 1 : 2,
               .src_scale_y = src_height == height ? 1 : 2,
               .dest_tiles_per_row = dst_tile_config.tiles_per_row,
               .src_tiles_per_row = src_tile_config.tiles_per_row,
               .dest_tile_width_log2 = dst_tile_config.tile_width_log2,
               .dest_tile_height_log2 = dst_tile_config.tile_height_log2,
               .src_tile_width_log2 = src_tile_config.tile_width_log2,
               .src_tile_height_log2 = src_tile_config.tile_height_log2,
            };

            libagx_mipmap_unorm8x4_struct(cmd, agx_2d(width, height),
                                          launch_barrier, args);
         }
         if (track_overlap)
            hk_xfer_overlap_end(cmd, was_overlap);
         if (vk_command_buffer_has_error(&cmd->vk))
            goto out;

         if (cmd->current_cs.cs) {
            hk_drm_attachment_set_add(&cmd->current_cs.cs->compute_attachments,
                                      src_base, src->planes[0].layout.size_B);
            hk_drm_attachment_set_add(&cmd->current_cs.cs->compute_attachments,
                                      dst_base, dst->planes[0].layout.size_B);
         }
      }
   }

out:
   cmd->state.xfer_global_store_recording = was_global_store;
}

enum hk_1to1_rgba8_blit_mode {
   HK_1TO1_BLIT_MODE_UNSUPPORTED = 0,
   HK_1TO1_BLIT_MODE_BLOCK,
   HK_1TO1_BLIT_MODE_GEN10,
   HK_1TO1_BLIT_MODE_RAW_LINEAR,
   HK_1TO1_BLIT_MODE_RAW_GPU_TILED,
};

struct hk_1to1_block_blit_key {
   enum hk_meta_object_key_type key_type;
   uint8_t exact_tile;
   uint8_t flip_x;
   uint8_t flip_y;
   uint8_t pad;
};
static_assert(sizeof(struct hk_1to1_block_blit_key) == 8,
              "1:1 block blit key must have no implicit padding");

struct hk_1to1_block_blit_push {
   uint32_t src_x0;
   uint32_t src_y0;
   uint32_t dst_x0;
   uint32_t dst_y0;
   uint32_t width;
   uint32_t height;
};
static_assert(sizeof(struct hk_1to1_block_blit_push) == 24,
              "1:1 block blit push data must be tightly packed");

#define blit_block_push(b, field)                                              \
   nir_load_push_constant(                                                     \
      b, 1, sizeof(((struct hk_1to1_block_blit_push *)0)->field) * 8,          \
      nir_imm_int(b, offsetof(struct hk_1to1_block_blit_push, field)))

static nir_shader *
build_1to1_block_blit_shader(const struct hk_1to1_block_blit_key *key)
{
   nir_builder build = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "hk-1to1-block-blit");
   nir_builder *b = &build;
   const enum pipe_format isa_format =
      ail_pixel_format[PIPE_FORMAT_R8G8B8A8_UINT].renderable;
   assert(isa_format != PIPE_FORMAT_NONE);

   b->shader->info.workgroup_size[0] = HK_G17P_BLOCK_MIP_WG;
   b->shader->info.workgroup_size[1] = HK_G17P_BLOCK_MIP_WG;

   nir_variable *texture = nir_variable_create(
      b->shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, true, GLSL_TYPE_UINT),
      "source");
   texture->data.descriptor_set = 0;
   texture->data.binding = 0;

   nir_variable *image = nir_variable_create(
      b->shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT), "dest");
   image->data.descriptor_set = 0;
   image->data.binding = 1;
   image->data.image.format = PIPE_FORMAT_R8G8B8A8_UINT;
   image->data.access = ACCESS_NON_READABLE;

   nir_def *lid = nir_trim_vector(b, nir_load_local_invocation_id(b), 2);
   nir_def *lid_x = nir_channel(b, lid, 0);
   nir_def *lid_y = nir_channel(b, lid, 1);
   nir_def *wg = nir_trim_vector(b, nir_load_workgroup_id(b), 2);
   nir_def *tile_x = nir_ishl_imm(b, nir_channel(b, wg, 0), 5);
   nir_def *tile_y = nir_ishl_imm(b, nir_channel(b, wg, 1), 5);

   nir_def *src_x0 = blit_block_push(b, src_x0);
   nir_def *src_y0 = blit_block_push(b, src_y0);
   nir_def *max_x =
      key->exact_tile ? NULL : nir_iadd_imm(b, blit_block_push(b, width), -1);
   nir_def *max_y =
      key->exact_tile ? NULL : nir_iadd_imm(b, blit_block_push(b, height), -1);
   nir_def *zero = nir_imm_int(b, 0);

   /* Issue all four texture fetches before the first imageblock store so each
    * invocation hides texture latency; each 32-lane warp covers a 16x2 strip
    * inside a single 16x16 source tile. */
   nir_def *texels[4];
   nir_def *coords[4];
   unsigned idx = 0;
   for (unsigned oy = 0; oy < HK_G17P_BLOCK_MIP_TILE;
        oy += HK_G17P_BLOCK_MIP_WG) {
      nir_def *ly = nir_iadd_imm(b, lid_y, oy);
      nir_def *dy = nir_iadd(b, tile_y, ly);
      if (!key->exact_tile)
         dy = nir_umin(b, dy, max_y);
      nir_def *sy =
         key->flip_y ? nir_isub(b, src_y0, dy) : nir_iadd(b, src_y0, dy);

      for (unsigned ox = 0; ox < HK_G17P_BLOCK_MIP_TILE;
           ox += HK_G17P_BLOCK_MIP_WG) {
         nir_def *lx = nir_iadd_imm(b, lid_x, ox);
         nir_def *dx = nir_iadd(b, tile_x, lx);
         if (!key->exact_tile)
            dx = nir_umin(b, dx, max_x);
         nir_def *sx =
            key->flip_x ? nir_isub(b, src_x0, dx) : nir_iadd(b, src_x0, dx);

         texels[idx] = nir_txf(
            b, nir_vec3(b, sx, sy, zero),
            .texture_deref = nir_build_deref_var(b, texture));
         nir_def_as_tex(texels[idx])->backend_flags = AGX_TEXTURE_FLAG_NO_CLAMP;
         coords[idx] = nir_u2u16(b, nir_vec2(b, lx, ly));
         ++idx;
      }
   }

   for (unsigned i = 0; i < 4; ++i) {
      nir_store_local_pixel_agx(b, nir_u2u16(b, texels[i]),
                                nir_imm_intN_t(b, 1, 16), coords[i], .base = 0,
                                .write_mask = 0xf, .format = isa_format,
                                .explicit_coord = true);
   }
   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP);

   nir_push_if(b, nir_ieq_imm(b, nir_ior(b, lid_x, lid_y), 0));
   {
      nir_def *origin = nir_vec2(
         b, nir_iadd(b, blit_block_push(b, dst_x0), tile_x),
         nir_iadd(b, blit_block_push(b, dst_y0), tile_y));
      nir_image_deref_store_block_agx(
         b, &nir_build_deref_var(b, image)->def, nir_imm_int(b, 0), origin,
         .format = isa_format, .image_dim = GLSL_SAMPLER_DIM_2D,
         .image_array = false, .explicit_coord = true);
   }
   nir_pop_if(b, NULL);
   b->shader->info.cs.image_block_size_per_thread_agx = 4;
   return b->shader;
}

#undef blit_block_push

static VkResult
hk_1to1_block_blit_pipeline(struct hk_device *dev,
                            const struct hk_1to1_block_blit_key *key,
                            VkPipelineLayout *layout_out,
                            VkPipeline *pipeline_out)
{
   const VkDescriptorSetLayoutBinding bindings[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   };
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(struct hk_1to1_block_blit_push),
   };
   static const char layout_key[] = "hk-1to1-block-blit-layout";

   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, &set_info, &push_range, layout_key,
      sizeof(layout_key), layout_out);
   if (unlikely(result != VK_SUCCESS))
      return result;

   VkPipeline cached = vk_meta_lookup_pipeline(&dev->meta, key, sizeof(*key));
   if (cached != VK_NULL_HANDLE) {
      *pipeline_out = cached;
      return VK_SUCCESS;
   }

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_1to1_block_blit_shader(key),
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_info,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *layout_out,
   };

   result = vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &info, key,
                                            sizeof(*key), pipeline_out);
   ralloc_free(nir_info.nir);
   return result;
}

struct hk_1to1_gen10_blit_key {
   enum hk_meta_object_key_type key_type;
   uint8_t flip_x;
   uint8_t flip_y;
   uint8_t pad[2];
};
static_assert(sizeof(struct hk_1to1_gen10_blit_key) == 8,
              "1:1 Gen10 blit key must have no implicit padding");

struct hk_1to1_gen10_blit_push {
   uint32_t tile_x0;
   uint32_t tile_y0;
   uint32_t src_x0;
   uint32_t src_y0;
   uint32_t dst_x0;
   uint32_t dst_y0;
   uint32_t width;
   uint32_t height;
};
static_assert(sizeof(struct hk_1to1_gen10_blit_push) == 32,
              "1:1 Gen10 blit push data must be tightly packed");

#define blit_gen10_push(b, field)                                              \
   nir_load_push_constant(                                                     \
      b, 1, sizeof(((struct hk_1to1_gen10_blit_push *)0)->field) * 8,          \
      nir_imm_int(b, offsetof(struct hk_1to1_gen10_blit_push, field)))

static nir_shader *
build_1to1_gen10_blit_shader(const struct hk_1to1_gen10_blit_key *key)
{
   nir_builder build = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "hk-1to1-gen10-blit");
   nir_builder *b = &build;
   const unsigned wg_dim = HK_GEN10_MIP_WG_SIZE;
   b->shader->info.workgroup_size[0] = wg_dim;
   b->shader->info.workgroup_size[1] = wg_dim;

   nir_variable *texture = nir_variable_create(
      b->shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, true, GLSL_TYPE_UINT),
      "source");
   texture->data.descriptor_set = 0;
   texture->data.binding = 0;

   nir_variable *dst_img = nir_variable_create(
      b->shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT), "dest");
   dst_img->data.descriptor_set = 0;
   dst_img->data.binding = 1;
   dst_img->data.image.format = PIPE_FORMAT_R8G8B8A8_UINT;
   dst_img->data.access = ACCESS_NON_READABLE;

   /* Align each 16x16 Morton workgroup to a 16x16 destination compression
    * block so no two workgroups contend on the same block. */
   nir_def *lid = nir_load_local_invocation_id(b);
   nir_def *index = nir_ior(b, nir_channel(b, lid, 0),
                            nir_ishl_imm(b, nir_channel(b, lid, 1), 4));
   nir_def *wg = nir_load_workgroup_id(b);
   nir_def *px = nir_iadd(
      b, blit_gen10_push(b, tile_x0),
      nir_ior(b, nir_ishl_imm(b, nir_channel(b, wg, 0), 4),
              hk_nir_compact_bits_8(b, index)));
   nir_def *py = nir_iadd(
      b, blit_gen10_push(b, tile_y0),
      nir_ior(b, nir_ishl_imm(b, nir_channel(b, wg, 1), 4),
              hk_nir_compact_bits_8(b, nir_ushr_imm(b, index, 1))));

   nir_def *dx = nir_isub(b, px, blit_gen10_push(b, dst_x0));
   nir_def *dy = nir_isub(b, py, blit_gen10_push(b, dst_y0));
   nir_if *x_if = nir_push_if(b, nir_ult(b, dx, blit_gen10_push(b, width)));
   x_if->control = nir_selection_control_dont_flatten;
   nir_if *y_if = nir_push_if(b, nir_ult(b, dy, blit_gen10_push(b, height)));
   y_if->control = nir_selection_control_dont_flatten;
   {
      nir_def *src_x0 = blit_gen10_push(b, src_x0);
      nir_def *src_y0 = blit_gen10_push(b, src_y0);
      nir_def *sx =
         key->flip_x ? nir_isub(b, src_x0, dx) : nir_iadd(b, src_x0, dx);
      nir_def *sy =
         key->flip_y ? nir_isub(b, src_y0, dy) : nir_iadd(b, src_y0, dy);
      nir_def *zero = nir_imm_int(b, 0);
      nir_def *texel =
         nir_txf(b, nir_vec3(b, sx, sy, zero),
                 .texture_deref = nir_build_deref_var(b, texture));
      nir_def_as_tex(texel)->backend_flags = AGX_TEXTURE_FLAG_NO_CLAMP;

      nir_image_deref_store(
         b, &nir_build_deref_var(b, dst_img)->def,
         nir_vec4(b, px, py, zero, zero), zero, texel, zero,
         .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = false,
         .format = PIPE_FORMAT_R8G8B8A8_UINT, .src_type = nir_type_uint32);
   }
   nir_pop_if(b, y_if);
   nir_pop_if(b, x_if);

   return b->shader;
}

#undef blit_gen10_push

static VkResult
hk_1to1_gen10_blit_pipeline(struct hk_device *dev,
                            const struct hk_1to1_gen10_blit_key *key,
                            VkPipelineLayout *layout_out,
                            VkPipeline *pipeline_out)
{
   const VkDescriptorSetLayoutBinding bindings[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   };
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(struct hk_1to1_gen10_blit_push),
   };
   static const char layout_key[] = "hk-1to1-gen10-blit-layout";

   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, &set_info, &push_range, layout_key,
      sizeof(layout_key), layout_out);
   if (unlikely(result != VK_SUCCESS))
      return result;

   VkPipeline cached = vk_meta_lookup_pipeline(&dev->meta, key, sizeof(*key));
   if (cached != VK_NULL_HANDLE) {
      *pipeline_out = cached;
      return VK_SUCCESS;
   }

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_1to1_gen10_blit_shader(key),
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_info,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *layout_out,
   };

   result = vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &info, key,
                                            sizeof(*key), pipeline_out);
   ralloc_free(nir_info.nir);
   return result;
}

struct hk_1to1_raw_blit_key {
   enum hk_meta_object_key_type key_type;
   uint8_t dst_tiled;
   uint8_t vec4;
   uint8_t flip_x;
   uint8_t flip_y;
};
static_assert(sizeof(struct hk_1to1_raw_blit_key) == 8,
              "1:1 raw blit key must have no implicit padding");

struct hk_1to1_raw_blit_push {
   uint64_t dst;
   uint32_t src_x0;
   uint32_t src_y0;
   uint32_t dst_x0;
   uint32_t dst_y0;
   uint32_t width;
   uint32_t height;
   /* Linear vec4: pitch >> 4; linear scalar: byte pitch; tiled: tiles/row. */
   uint32_t row_stride;
   uint32_t tile_width_log2;
   uint32_t tile_height_log2;
   uint32_t pad;
};
static_assert(sizeof(struct hk_1to1_raw_blit_push) == 48,
              "1:1 raw blit push data must be tightly packed");

#define blit_raw_push(b, field)                                                \
   nir_load_push_constant(                                                     \
      b, 1, sizeof(((struct hk_1to1_raw_blit_push *)0)->field) * 8,            \
      nir_imm_int(b, offsetof(struct hk_1to1_raw_blit_push, field)))

static nir_def *
hk_nir_pack_rgba8_u32(nir_builder *b, nir_def *v)
{
   return nir_ior(
      b,
      nir_ior(b, nir_iand_imm(b, nir_channel(b, v, 0), 0xff),
              nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 1), 0xff), 8)),
      nir_ior(
         b, nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 2), 0xff), 16),
         nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 3), 0xff), 24)));
}

static nir_shader *
build_1to1_raw_blit_shader(const struct hk_1to1_raw_blit_key *key)
{
   assert(!key->dst_tiled || !key->vec4);

   nir_builder build = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "hk-1to1-raw-blit");
   nir_builder *b = &build;

   if (key->dst_tiled) {
      b->shader->info.workgroup_size[0] = 16;
      b->shader->info.workgroup_size[1] = 16;
   } else if (key->vec4) {
      b->shader->info.workgroup_size[0] = 16;
      b->shader->info.workgroup_size[1] = 8;
   } else {
      b->shader->info.workgroup_size[0] = 32;
      b->shader->info.workgroup_size[1] = 8;
   }

   nir_variable *texture = nir_variable_create(
      b->shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, true, GLSL_TYPE_UINT),
      "source");
   texture->data.descriptor_set = 0;
   texture->data.binding = 0;

   nir_def *lid = nir_load_local_invocation_id(b);
   nir_def *lid_x = nir_channel(b, lid, 0);
   nir_def *lid_y = nir_channel(b, lid, 1);
   nir_def *wg = nir_load_workgroup_id(b);
   nir_def *wg_x = nir_channel(b, wg, 0);
   nir_def *wg_y = nir_channel(b, wg, 1);
   nir_def *zero = nir_imm_int(b, 0);

   if (!key->dst_tiled && key->vec4) {
      nir_def *x_vec4 = nir_ior(b, nir_ishl_imm(b, wg_x, 4), lid_x);
      nir_def *dy = nir_ior(b, nir_ishl_imm(b, wg_y, 3), lid_y);
      nir_def *width_vec4 = nir_ushr_imm(b, blit_raw_push(b, width), 2);

      nir_if *x_if = nir_push_if(b, nir_ult(b, x_vec4, width_vec4));
      x_if->control = nir_selection_control_dont_flatten;
      nir_if *y_if = nir_push_if(b, nir_ult(b, dy, blit_raw_push(b, height)));
      y_if->control = nir_selection_control_dont_flatten;
      {
         nir_def *src_x0 = blit_raw_push(b, src_x0);
         nir_def *src_y0 = blit_raw_push(b, src_y0);
         nir_def *dx0 = nir_ishl_imm(b, x_vec4, 2);
         nir_def *sy =
            key->flip_y ? nir_isub(b, src_y0, dy) : nir_iadd(b, src_y0, dy);

         nir_def *texels[4];
         for (unsigned i = 0; i < 4; ++i) {
            nir_def *dx = nir_ior_imm(b, dx0, i);
            nir_def *sx =
               key->flip_x ? nir_isub(b, src_x0, dx) : nir_iadd(b, src_x0, dx);
            texels[i] = nir_txf(
               b, nir_vec3(b, sx, sy, zero),
               .texture_deref = nir_build_deref_var(b, texture));
            nir_def_as_tex(texels[i])->backend_flags =
               AGX_TEXTURE_FLAG_NO_CLAMP;
         }

         nir_def *words[4];
         for (unsigned i = 0; i < 4; ++i)
            words[i] = hk_nir_pack_rgba8_u32(b, texels[i]);

         nir_def *idx_vec4 =
            nir_iadd(b, nir_imul(b, dy, blit_raw_push(b, row_stride)), x_vec4);
         nir_def *addr = nir_iadd(
            b, blit_raw_push(b, dst),
            nir_ishl_imm(b, nir_u2u64(b, idx_vec4), 4));
         nir_store_global(b, nir_vec(b, words, 4), addr, .align_mul = 16);
      }
      nir_pop_if(b, y_if);
      nir_pop_if(b, x_if);
      return b->shader;
   }

   nir_def *dx, *dy;
   if (key->dst_tiled) {
      nir_def *inv = nir_ior(b, lid_x, nir_ishl_imm(b, lid_y, 4));
      dx = nir_ior(b, nir_ishl_imm(b, wg_x, 4), hk_nir_compact_bits_8(b, inv));
      dy = nir_ior(b, nir_ishl_imm(b, wg_y, 4),
                   hk_nir_compact_bits_8(b, nir_ushr_imm(b, inv, 1)));
   } else {
      dx = nir_ior(b, nir_ishl_imm(b, wg_x, 5), lid_x);
      dy = nir_ior(b, nir_ishl_imm(b, wg_y, 3), lid_y);
   }

   nir_if *x_if = nir_push_if(b, nir_ult(b, dx, blit_raw_push(b, width)));
   x_if->control = nir_selection_control_dont_flatten;
   nir_if *y_if = nir_push_if(b, nir_ult(b, dy, blit_raw_push(b, height)));
   y_if->control = nir_selection_control_dont_flatten;
   {
      nir_def *src_x0 = blit_raw_push(b, src_x0);
      nir_def *src_y0 = blit_raw_push(b, src_y0);
      nir_def *sx =
         key->flip_x ? nir_isub(b, src_x0, dx) : nir_iadd(b, src_x0, dx);
      nir_def *sy =
         key->flip_y ? nir_isub(b, src_y0, dy) : nir_iadd(b, src_y0, dy);
      nir_def *texel =
         nir_txf(b, nir_vec3(b, sx, sy, zero),
                 .texture_deref = nir_build_deref_var(b, texture));
      nir_def_as_tex(texel)->backend_flags = AGX_TEXTURE_FLAG_NO_CLAMP;
      nir_def *word = hk_nir_pack_rgba8_u32(b, texel);

      nir_def *addr;
      if (key->dst_tiled) {
         nir_def *px = nir_iadd(b, blit_raw_push(b, dst_x0), dx);
         nir_def *py = nir_iadd(b, blit_raw_push(b, dst_y0), dy);
         nir_def *tw_log2 = blit_raw_push(b, tile_width_log2);
         nir_def *th_log2 = blit_raw_push(b, tile_height_log2);
         nir_def *tx_mask =
            nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), tw_log2), -1);
         nir_def *ty_mask =
            nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), th_log2), -1);
         nir_def *tile = nir_iadd(
            b,
            nir_imul(b, nir_ushr(b, py, th_log2), blit_raw_push(b, row_stride)),
            nir_ushr(b, px, tw_log2));
         nir_def *morton = nir_ior(
            b, hk_nir_spread_bits(b, nir_iand(b, px, tx_mask)),
            nir_ishl_imm(b, hk_nir_spread_bits(b, nir_iand(b, py, ty_mask)), 1));
         nir_def *element = nir_ior(
            b, nir_ishl(b, tile, nir_iadd(b, tw_log2, th_log2)), morton);
         addr = nir_iadd(b, blit_raw_push(b, dst),
                         nir_ishl_imm(b, nir_u2u64(b, element), 2));
      } else {
         nir_def *row_off =
            nir_umul_2x32_64(b, dy, blit_raw_push(b, row_stride));
         addr = nir_iadd(b, nir_iadd(b, blit_raw_push(b, dst), row_off),
                         nir_ishl_imm(b, nir_u2u64(b, dx), 2));
      }

      nir_store_global(b, word, addr, .align_mul = 4);
   }
   nir_pop_if(b, y_if);
   nir_pop_if(b, x_if);

   return b->shader;
}

#undef blit_raw_push

static VkResult
hk_1to1_raw_blit_pipeline(struct hk_device *dev,
                          const struct hk_1to1_raw_blit_key *key,
                          VkPipelineLayout *layout_out,
                          VkPipeline *pipeline_out)
{
   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(struct hk_1to1_raw_blit_push),
   };
   static const char layout_key[] = "hk-1to1-raw-blit-layout";

   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, &set_info, &push_range, layout_key,
      sizeof(layout_key), layout_out);
   if (unlikely(result != VK_SUCCESS))
      return result;

   VkPipeline cached = vk_meta_lookup_pipeline(&dev->meta, key, sizeof(*key));
   if (cached != VK_NULL_HANDLE) {
      *pipeline_out = cached;
      return VK_SUCCESS;
   }

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_1to1_raw_blit_shader(key),
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_info,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *layout_out,
   };

   result = vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &info, key,
                                            sizeof(*key), pipeline_out);
   ralloc_free(nir_info.nir);
   return result;
}

static enum hk_1to1_rgba8_blit_mode
hk_1to1_rgba8_blit_region_mode(const struct hk_device *dev,
                               const struct hk_image *src,
                               const struct hk_image *dst,
                               const VkImageBlit2 *region,
                               struct hk_1to1_rgba8_blit_plan *plan_out)
{
   const enum agx_chip chip = dev->dev.chip;
   const struct vk_physical_device *pdev = dev->vk.physical;
   const uint32_t max_gx = pdev->properties.maxComputeWorkGroupCount[0];
   const uint32_t max_gy = pdev->properties.maxComputeWorkGroupCount[1];
   if (!max_gx || !max_gy)
      return HK_1TO1_BLIT_MODE_UNSUPPORTED;

   const uint32_t src_level = region->srcSubresource.mipLevel;
   const uint32_t dst_level = region->dstSubresource.mipLevel;
   if (region->srcSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
       region->dstSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
       src_level >= src->vk.mip_levels || dst_level >= dst->vk.mip_levels)
      return HK_1TO1_BLIT_MODE_UNSUPPORTED;

   const uint32_t src_layers =
      vk_image_subresource_layer_count(&src->vk, &region->srcSubresource);
   const uint32_t dst_layers =
      vk_image_subresource_layer_count(&dst->vk, &region->dstSubresource);
   if (src_layers == 0 || src_layers != dst_layers ||
       region->srcSubresource.baseArrayLayer > src->vk.array_layers ||
       src_layers >
          src->vk.array_layers - region->srcSubresource.baseArrayLayer ||
       region->dstSubresource.baseArrayLayer > dst->vk.array_layers ||
       dst_layers >
          dst->vk.array_layers - region->dstSubresource.baseArrayLayer)
      return HK_1TO1_BLIT_MODE_UNSUPPORTED;

   const uint32_t src_mip_w = u_minify(src->vk.extent.width, src_level);
   const uint32_t src_mip_h = u_minify(src->vk.extent.height, src_level);
   const uint32_t dst_mip_w = u_minify(dst->vk.extent.width, dst_level);
   const uint32_t dst_mip_h = u_minify(dst->vk.extent.height, dst_level);

   struct hk_1to1_rgba8_blit_plan plan;
   if (!hk_1to1_rgba8_blit_region_plan(region, src_mip_w, src_mip_h, dst_mip_w,
                                       dst_mip_h, &plan))
      return HK_1TO1_BLIT_MODE_UNSUPPORTED;

   const struct ail_layout *dst_layout = &dst->planes[0].layout;
   if (dst_layout->tiling == AIL_TILING_LINEAR) {
      if (dst_layout->compressed || dst_layout->levels != 1 || dst_level != 0)
         return HK_1TO1_BLIT_MODE_UNSUPPORTED;

      const uint32_t pitch_B = ail_get_linear_stride_B(dst_layout, 0);
      const uint64_t dst_base = hk_image_base_address(dst, 0);
      if (pitch_B < 4 || (pitch_B & 3u) != 0 || (dst_base & 3u) != 0)
         return HK_1TO1_BLIT_MODE_UNSUPPORTED;

      const uint64_t last_layer =
         region->dstSubresource.baseArrayLayer + dst_layers - 1;
      const uint64_t layer_off = ail_get_layer_level_B(dst_layout, last_layer, 0);
      const uint64_t rect_end =
         (uint64_t)(plan.dst_y0 + plan.height - 1) * pitch_B +
         (uint64_t)(plan.dst_x0 + plan.width) * 4u;
      if (layer_off > dst_layout->size_B ||
          rect_end > dst_layout->size_B - layer_off)
         return HK_1TO1_BLIT_MODE_UNSUPPORTED;

      /* Scalar linear uses 32x8; vec4 linear uses 16x8 over width/4. Check
       * the larger grid so both shapes fit within maxComputeWorkGroupCount. */
      if (DIV_ROUND_UP(plan.width, 32u) > max_gx ||
          DIV_ROUND_UP(plan.height, 8u) > max_gy)
         return HK_1TO1_BLIT_MODE_UNSUPPORTED;

      *plan_out = plan;
      return HK_1TO1_BLIT_MODE_RAW_LINEAR;
   }

   if (dst_layout->tiling != AIL_TILING_GPU)
      return HK_1TO1_BLIT_MODE_UNSUPPORTED;

   if (dst_layout->compressed &&
       ail_is_level_logically_compressed(dst_layout, dst_level)) {
      if (!ail_is_view_compatible(dst_layout, PIPE_FORMAT_R8G8B8A8_UINT))
         return HK_1TO1_BLIT_MODE_UNSUPPORTED;

      if (agx_chip_hal300_path(chip) &&
          hk_chip_supports_compressed_storage_pbe(chip)) {
         const uint64_t dst_base = hk_image_base_address(dst, 0);
         if (!dst_base || (dst_base & 0x3fu) != 0 ||
             ((dst_base + dst_layout->metadata_offset_B) & 0xfu) != 0 ||
             (dst->vk.array_layers > 1 &&
              (!dst_layout->layer_stride_B ||
               (dst_layout->layer_stride_B & 0x3fu) != 0 ||
               !dst_layout->compression_layer_stride_B ||
               (dst_layout->compression_layer_stride_B & 0xfu) != 0)))
            return HK_1TO1_BLIT_MODE_UNSUPPORTED;

         const uint32_t tile_x0 = plan.dst_x0 & ~15u;
         const uint32_t tile_y0 = plan.dst_y0 & ~15u;
         const uint32_t gx =
            DIV_ROUND_UP((plan.dst_x0 + plan.width) - tile_x0,
                         HK_GEN10_MIP_WG_SIZE);
         const uint32_t gy =
            DIV_ROUND_UP((plan.dst_y0 + plan.height) - tile_y0,
                         HK_GEN10_MIP_WG_SIZE);
         if (gx > max_gx || gy > max_gy)
            return HK_1TO1_BLIT_MODE_UNSUPPORTED;

         *plan_out = plan;
         return HK_1TO1_BLIT_MODE_GEN10;
      }

      if (hk_g17p_block_mip_supported(chip) &&
          dst_layout->policy != AIL_LAYOUT_POLICY_M5 &&
          !(dst->g17p_storage_decomp &&
            p_atomic_read(&dst->g17p_storage_demoted)) &&
          hk_g17p_block_upload_region_aligned(dst_mip_w, dst_mip_h,
                                              (int32_t)plan.dst_x0,
                                              (int32_t)plan.dst_y0, plan.width,
                                              plan.height) &&
          DIV_ROUND_UP(plan.width, HK_G17P_BLOCK_MIP_TILE) <= max_gx &&
          DIV_ROUND_UP(plan.height, HK_G17P_BLOCK_MIP_TILE) <= max_gy) {
         *plan_out = plan;
         return HK_1TO1_BLIT_MODE_BLOCK;
      }

      return HK_1TO1_BLIT_MODE_UNSUPPORTED;
   }

   /* Uncompressed GPU-tiled destination (including uncompressed mip tails of
    * compressed images). */
   const struct ail_tile dst_tile = dst_layout->tilesize_el[dst_level];
   struct hk_g17p_tile_address_config tiles;
   if (!hk_g17p_tile_address_config_init(dst_layout->stride_el[dst_level],
                                         dst_tile.width_el, dst_tile.height_el,
                                         &tiles) ||
       DIV_ROUND_UP(plan.width, 16u) > max_gx ||
       DIV_ROUND_UP(plan.height, 16u) > max_gy)
      return HK_1TO1_BLIT_MODE_UNSUPPORTED;

   *plan_out = plan;
   return HK_1TO1_BLIT_MODE_RAW_GPU_TILED;
}

static inline bool
hk_cmd_queue_has_graphics(const struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (agx_compute_only(&dev->dev) || !cmd->vk.pool)
      return false;

   const struct hk_physical_device *pdev = hk_device_physical(dev);
   const uint32_t family = cmd->vk.pool->queue_family_index;
   return family < pdev->queue_family_count &&
          (pdev->queue_families[family].queue_flags & VK_QUEUE_GRAPHICS_BIT);
}

static bool
hk_1to1_rgba8_blit_supported(const struct hk_cmd_buffer *cmd,
                             const struct hk_image *src,
                             const struct hk_image *dst,
                             const VkBlitImageInfo2 *info)
{
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const enum agx_chip chip = dev->dev.chip;
   if (!(hk_g17p_block_mip_supported(chip) || agx_chip_hal300_path(chip)) ||
       info->regionCount == 0 ||
       (info->filter != VK_FILTER_NEAREST &&
        info->filter != VK_FILTER_LINEAR) ||
       src->vk.image_type != VK_IMAGE_TYPE_2D ||
       dst->vk.image_type != VK_IMAGE_TYPE_2D ||
       src->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       dst->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       src->plane_count != 1 || dst->plane_count != 1 ||
       src->planes[0].sparse_map || dst->planes[0].sparse_map ||
       (src->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) ||
       (dst->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT))
      return false;

   bool swap_rb = false;
   if (!hk_1to1_rgba8_blit_formats(src->vk.format, dst->vk.format, &swap_rb))
      return false;

   const struct ail_layout *src_layout = &src->planes[0].layout;
   const struct ail_layout *dst_layout = &dst->planes[0].layout;
   if (ail_get_blocksize_B(src_layout) != 4 ||
       ail_get_blocksize_B(dst_layout) != 4 ||
       !ail_is_view_compatible(src_layout, PIPE_FORMAT_R8G8B8A8_UINT))
      return false;

   if (src_layout->tiling == AIL_TILING_LINEAR) {
      /* pack_texture() sets cfg.layer_stride_linear = layer_stride_B - 0x80
       * for 2D_ARRAY views and cfg.stride = linear_stride_B - 16. */
      if (src_layout->compressed || src_layout->levels != 1 ||
          ail_get_linear_stride_B(src_layout, 0) < 16 ||
          src_layout->layer_stride_B < 0x80)
         return false;
   } else if (src_layout->tiling != AIL_TILING_GPU) {
      return false;
   }

   if ((src->vk.array_layers > 1 && !src_layout->layer_stride_B) ||
       (dst->vk.array_layers > 1 && !dst_layout->layer_stride_B))
      return false;

   const uint64_t src_base = hk_image_base_address(src, 0);
   const uint64_t dst_base = hk_image_base_address(dst, 0);
   if (!src_base || !dst_base)
      return false;
   if (src != dst &&
       (__atomic_load_n(&src->has_va_alias, __ATOMIC_SEQ_CST) != 0 ||
        __atomic_load_n(&dst->has_va_alias, __ATOMIC_SEQ_CST) != 0 ||
        hk_g17p_va_ranges_overlap(src_base, src_layout->size_B,
                                  dst_base, dst_layout->size_B)))
      return false;

   const bool queue_has_graphics = hk_cmd_queue_has_graphics(cmd);
   const uint64_t max_gen10_pixels = hk_fs2cs_max_pixels(chip);

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageBlit2 *region = &info->pRegions[r];
      struct hk_1to1_rgba8_blit_plan plan;
      const enum hk_1to1_rgba8_blit_mode mode =
         hk_1to1_rgba8_blit_region_mode(dev, src, dst, region, &plan);
      if (mode == HK_1TO1_BLIT_MODE_UNSUPPORTED)
         return false;

      if (mode == HK_1TO1_BLIT_MODE_GEN10 && queue_has_graphics) {
         const uint32_t layers =
            vk_image_subresource_layer_count(&dst->vk, &region->dstSubresource);
         const uint64_t slice_px = (uint64_t)plan.width * plan.height;
         const uint64_t pass_px =
            layers && slice_px > UINT64_MAX / layers
               ? UINT64_MAX
               : slice_px * layers;
         if (hk_gen10_compressed_transfer_use_tile_pass(
                pass_px, max_gen10_pixels, true))
            return false;
      }

      if (src == dst) {
         const uint32_t dl = region->dstSubresource.mipLevel;
         const uint32_t db = region->dstSubresource.baseArrayLayer;
         const uint32_t dc =
            vk_image_subresource_layer_count(&dst->vk, &region->dstSubresource);
         for (uint32_t s = 0; s < info->regionCount; ++s) {
            const VkImageBlit2 *sr = &info->pRegions[s];
            if (sr->srcSubresource.mipLevel != dl)
               continue;
            const uint32_t sb = sr->srcSubresource.baseArrayLayer;
            const uint32_t sc =
               vk_image_subresource_layer_count(&src->vk, &sr->srcSubresource);
            if (sb < db + dc && db < sb + sc)
               return false;
         }
      }
   }

   return true;
}

static void
hk_1to1_rgba8_blit(struct hk_cmd_buffer *cmd, struct hk_image *src,
                   struct hk_image *dst, const VkBlitImageInfo2 *info)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkCommandBuffer handle = vk_command_buffer_to_handle(&cmd->vk);
   const struct ail_layout *src_layout = &src->planes[0].layout;
   const struct ail_layout *dst_layout = &dst->planes[0].layout;

   bool swap_rb = false;
   ASSERTED const bool fmt_ok =
      hk_1to1_rgba8_blit_formats(src->vk.format, dst->vk.format, &swap_rb);
   assert(fmt_ok);

   const VkComponentMapping src_components =
      swap_rb ? (VkComponentMapping){
                   .r = VK_COMPONENT_SWIZZLE_B,
                   .g = VK_COMPONENT_SWIZZLE_G,
                   .b = VK_COMPONENT_SWIZZLE_R,
                   .a = VK_COMPONENT_SWIZZLE_A,
                }
              : (VkComponentMapping){
                   .r = VK_COMPONENT_SWIZZLE_IDENTITY,
                   .g = VK_COMPONENT_SWIZZLE_IDENTITY,
                   .b = VK_COMPONENT_SWIZZLE_IDENTITY,
                   .a = VK_COMPONENT_SWIZZLE_IDENTITY,
                };

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageBlit2 *region = &info->pRegions[r];
      struct hk_1to1_rgba8_blit_plan plan;
      const enum hk_1to1_rgba8_blit_mode mode =
         hk_1to1_rgba8_blit_region_mode(dev, src, dst, region, &plan);
      assert(mode != HK_1TO1_BLIT_MODE_UNSUPPORTED);

      const uint32_t src_level = region->srcSubresource.mipLevel;
      const uint32_t dst_level = region->dstSubresource.mipLevel;
      const uint32_t layers =
         vk_image_subresource_layer_count(&src->vk, &region->srcSubresource);

      /* Two Gen10 compressed storage-PBE regions targeting the same mip+layer
       * may share a 16x16 compression block along their border; flush CDM
       * visibility and separate their CDM dispatches with an explicit CDM
       * dependency when a prior region touched the same subresource. */
      if (mode == HK_1TO1_BLIT_MODE_GEN10 && r > 0) {
         const uint32_t db = region->dstSubresource.baseArrayLayer;
         bool same_dst = false;
         for (uint32_t p = 0; p < r; ++p) {
            const VkImageBlit2 *pr = &info->pRegions[p];
            if (pr->dstSubresource.mipLevel != dst_level)
               continue;
            const uint32_t pb = pr->dstSubresource.baseArrayLayer;
            const uint32_t pc =
               vk_image_subresource_layer_count(&dst->vk, &pr->dstSubresource);
            if (pb < db + layers && db < pb + pc) {
               same_dst = true;
               break;
            }
         }
         if (same_dst) {
            struct hk_cs *prev_cs = cmd->current_cs.cs;
            if (prev_cs) {
               const bool alias_scope = hk_cmd_alias_scope(cmd);
               if (hk_cdm_visibility_flush_needed(dev, prev_cs, alias_scope)) {
                  hk_cdm_ensure_flush_space(cmd, prev_cs);
                  if (!vk_command_buffer_has_error(&cmd->vk))
                     hk_cdm_visibility_flush(dev, prev_cs, alias_scope);
               }
               if (!alias_scope && !vk_command_buffer_has_error(&cmd->vk))
                  hk_cdm_note_alias_site(cmd, prev_cs);
               hk_cmd_buffer_end_compute(cmd);
               if (vk_command_buffer_has_error(&cmd->vk))
                  return;
            } else {
               prev_cs = cmd->sync.last_any[HK_SYNC_CDM];
            }
            if (prev_cs) {
               const enum hk_sync_sq cs_sq = hk_sync_sq(prev_cs);
               struct hk_cs *next = hk_cmd_buffer_get_cs(cmd, true);
               if (next) {
                  struct hk_sync_dep dep[HK_SYNC_NUM_SQ] = {0};
                  dep[cs_sq].cut = prev_cs;
                  hk_sync_apply_dep(cmd, next, dep);
               }
            }
         }
      }

      for (uint32_t l = 0; l < layers; ++l) {
         const uint32_t src_layer = region->srcSubresource.baseArrayLayer + l;
         const uint32_t dst_layer = region->dstSubresource.baseArrayLayer + l;

         VkImageView src_view;
         const VkImageViewUsageCreateInfo src_usage = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
         };
         const VkImageViewCreateInfo src_view_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
            .pNext = &src_usage,
            .image = hk_image_to_handle(src),
            .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            .format = VK_FORMAT_R8G8B8A8_UINT,
            .components = src_components,
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .baseMipLevel = src_level,
               .levelCount = 1,
               .baseArrayLayer = src_layer,
               .layerCount = 1,
            },
         };
         VkResult result = vk_meta_create_image_view(
            &cmd->vk, &dev->meta, &src_view_info, &src_view);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }

         if (mode == HK_1TO1_BLIT_MODE_BLOCK ||
             mode == HK_1TO1_BLIT_MODE_GEN10) {
            VkImageView dst_view;
            const VkImageViewUsageCreateInfo dst_usage = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
               .usage = VK_IMAGE_USAGE_STORAGE_BIT,
            };
            const VkImageViewCreateInfo dst_view_info = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
               .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
               .pNext = &dst_usage,
               .image = hk_image_to_handle(dst),
               .viewType = VK_IMAGE_VIEW_TYPE_2D,
               .format = VK_FORMAT_R8G8B8A8_UINT,
               .subresourceRange = {
                  .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                  .baseMipLevel = dst_level,
                  .levelCount = 1,
                  .baseArrayLayer = dst_layer,
                  .layerCount = 1,
               },
            };
            result = vk_meta_create_image_view(&cmd->vk, &dev->meta,
                                               &dst_view_info, &dst_view);
            if (unlikely(result != VK_SUCCESS)) {
               vk_command_buffer_set_error(&cmd->vk, result);
               return;
            }

            VkPipelineLayout layout;
            VkPipeline pipeline;
            uint32_t gx, gy;

            if (mode == HK_1TO1_BLIT_MODE_BLOCK) {
               const struct hk_1to1_block_blit_key key = {
                  .key_type = HK_META_OBJECT_KEY_1TO1_BLOCK_BLIT,
                  .exact_tile = plan.exact_tile,
                  .flip_x = plan.flip_x,
                  .flip_y = plan.flip_y,
               };
               result = hk_1to1_block_blit_pipeline(dev, &key, &layout,
                                                    &pipeline);
               if (unlikely(result != VK_SUCCESS)) {
                  vk_command_buffer_set_error(&cmd->vk, result);
                  return;
               }
               const struct hk_1to1_block_blit_push push = {
                  .src_x0 = plan.src_x0,
                  .src_y0 = plan.src_y0,
                  .dst_x0 = plan.dst_x0,
                  .dst_y0 = plan.dst_y0,
                  .width = plan.width,
                  .height = plan.height,
               };
               disp->CmdBindPipeline(handle, VK_PIPELINE_BIND_POINT_COMPUTE,
                                     pipeline);
               disp->CmdPushConstants(handle, layout,
                                      VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                      sizeof(push), &push);
               gx = DIV_ROUND_UP(plan.width, HK_G17P_BLOCK_MIP_TILE);
               gy = DIV_ROUND_UP(plan.height, HK_G17P_BLOCK_MIP_TILE);
            } else {
               const struct hk_1to1_gen10_blit_key key = {
                  .key_type = HK_META_OBJECT_KEY_1TO1_GEN10_BLIT,
                  .flip_x = plan.flip_x,
                  .flip_y = plan.flip_y,
               };
               result = hk_1to1_gen10_blit_pipeline(dev, &key, &layout,
                                                    &pipeline);
               if (unlikely(result != VK_SUCCESS)) {
                  vk_command_buffer_set_error(&cmd->vk, result);
                  return;
               }
               const uint32_t tile_x0 = plan.dst_x0 & ~15u;
               const uint32_t tile_y0 = plan.dst_y0 & ~15u;
               const struct hk_1to1_gen10_blit_push push = {
                  .tile_x0 = tile_x0,
                  .tile_y0 = tile_y0,
                  .src_x0 = plan.src_x0,
                  .src_y0 = plan.src_y0,
                  .dst_x0 = plan.dst_x0,
                  .dst_y0 = plan.dst_y0,
                  .width = plan.width,
                  .height = plan.height,
               };
               disp->CmdBindPipeline(handle, VK_PIPELINE_BIND_POINT_COMPUTE,
                                     pipeline);
               disp->CmdPushConstants(handle, layout,
                                      VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                      sizeof(push), &push);
               gx = DIV_ROUND_UP((plan.dst_x0 + plan.width) - tile_x0,
                                 HK_GEN10_MIP_WG_SIZE);
               gy = DIV_ROUND_UP((plan.dst_y0 + plan.height) - tile_y0,
                                 HK_GEN10_MIP_WG_SIZE);
            }

            const VkDescriptorImageInfo src_info = {
               .imageLayout = info->srcImageLayout,
               .imageView = src_view,
            };
            const VkDescriptorImageInfo dst_info = {
               .imageLayout = info->dstImageLayout,
               .imageView = dst_view,
            };
            const VkWriteDescriptorSet writes[2] = {
               {
                  .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                  .dstBinding = 0,
                  .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                  .descriptorCount = 1,
                  .pImageInfo = &src_info,
               },
               {
                  .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                  .dstBinding = 1,
                  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                  .descriptorCount = 1,
                  .pImageInfo = &dst_info,
               },
            };
            disp->CmdPushDescriptorSetKHR(handle,
                                          VK_PIPELINE_BIND_POINT_COMPUTE,
                                          layout, 0, 2, writes);
            if (vk_command_buffer_has_error(&cmd->vk))
               return;

            hk_meta_reserve_compute_attachment_pair(
               cmd, hk_image_base_address(src, 0), src_layout->size_B,
               hk_image_base_address(dst, 0), dst_layout->size_B);
            disp->CmdDispatch(handle, gx, gy, 1);
            if (vk_command_buffer_has_error(&cmd->vk))
               return;

            if (cmd->current_cs.cs) {
               hk_drm_attachment_set_add(&cmd->current_cs.cs->compute_attachments,
                                         hk_image_base_address(src, 0),
                                         src_layout->size_B);
               hk_drm_attachment_set_add(&cmd->current_cs.cs->compute_attachments,
                                         hk_image_base_address(dst, 0),
                                         dst_layout->size_B);
            }
            if (mode == HK_1TO1_BLIT_MODE_BLOCK && dst->g17p_storage_decomp) {
               hk_g17p_storage_cmd_mark_dirty(cmd, dst, dst_level, 1, dst_layer,
                                              1);
            }
         } else {
            const bool dst_tiled = mode == HK_1TO1_BLIT_MODE_RAW_GPU_TILED;
            struct hk_1to1_raw_blit_push push = {
               .src_x0 = plan.src_x0,
               .src_y0 = plan.src_y0,
               .dst_x0 = plan.dst_x0,
               .dst_y0 = plan.dst_y0,
               .width = plan.width,
               .height = plan.height,
            };
            bool vec4 = false;
            uint32_t gx, gy;

            if (dst_tiled) {
               const struct ail_tile dst_tile =
                  dst_layout->tilesize_el[dst_level];
               struct hk_g17p_tile_address_config tiles;
               ASSERTED const bool tile_ok = hk_g17p_tile_address_config_init(
                  dst_layout->stride_el[dst_level], dst_tile.width_el,
                  dst_tile.height_el, &tiles);
               assert(tile_ok);

               push.dst = hk_image_base_address(dst, 0) +
                          ail_get_layer_level_B(dst_layout, dst_layer, dst_level);
               push.row_stride = tiles.tiles_per_row;
               push.tile_width_log2 = tiles.tile_width_log2;
               push.tile_height_log2 = tiles.tile_height_log2;
               gx = DIV_ROUND_UP(plan.width, 16u);
               gy = DIV_ROUND_UP(plan.height, 16u);
            } else {
               const uint32_t pitch_B = ail_get_linear_stride_B(dst_layout, 0);
               const uint64_t dst_row0 =
                  hk_image_base_address(dst, 0) +
                  ail_get_layer_level_B(dst_layout, dst_layer, 0) +
                  (uint64_t)plan.dst_y0 * pitch_B +
                  (uint64_t)plan.dst_x0 * 4u;
               vec4 = hk_1to1_rgba8_blit_linear_use_vec4(dst_row0, pitch_B,
                                                         plan.width,
                                                         plan.height);
               push.dst = dst_row0;
               push.row_stride = vec4 ? (pitch_B >> 4) : pitch_B;
               gx = vec4 ? DIV_ROUND_UP(plan.width >> 2, 16u)
                         : DIV_ROUND_UP(plan.width, 32u);
               gy = DIV_ROUND_UP(plan.height, 8u);
            }

            const struct hk_1to1_raw_blit_key key = {
               .key_type = HK_META_OBJECT_KEY_1TO1_RAW_BLIT,
               .dst_tiled = dst_tiled,
               .vec4 = vec4,
               .flip_x = plan.flip_x,
               .flip_y = plan.flip_y,
            };
            VkPipelineLayout layout;
            VkPipeline pipeline;
            result = hk_1to1_raw_blit_pipeline(dev, &key, &layout, &pipeline);
            if (unlikely(result != VK_SUCCESS)) {
               vk_command_buffer_set_error(&cmd->vk, result);
               return;
            }

            const VkDescriptorImageInfo src_info = {
               .imageLayout = info->srcImageLayout,
               .imageView = src_view,
            };
            const VkWriteDescriptorSet write = {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstBinding = 0,
               .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
               .descriptorCount = 1,
               .pImageInfo = &src_info,
            };
            disp->CmdBindPipeline(handle, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  pipeline);
            disp->CmdPushDescriptorSetKHR(handle,
                                          VK_PIPELINE_BIND_POINT_COMPUTE,
                                          layout, 0, 1, &write);
            if (vk_command_buffer_has_error(&cmd->vk))
               return;

            disp->CmdPushConstants(handle, layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(push), &push);
            hk_meta_reserve_compute_attachment_pair(
               cmd, hk_image_base_address(src, 0), src_layout->size_B,
               hk_image_base_address(dst, 0), dst_layout->size_B);
            disp->CmdDispatch(handle, gx, gy, 1);
            if (vk_command_buffer_has_error(&cmd->vk))
               return;

            if (cmd->current_cs.cs) {
               hk_drm_attachment_set_add(&cmd->current_cs.cs->compute_attachments,
                                         hk_image_base_address(src, 0),
                                         src_layout->size_B);
               hk_drm_attachment_set_add(&cmd->current_cs.cs->compute_attachments,
                                         hk_image_base_address(dst, 0),
                                         dst_layout->size_B);
            }
         }
      }
   }
}

static enum pipe_format
hk_g17p_block_xfer_imgwblk_format(enum hk_g17p_block_xfer_fmt fmt)
{
   switch (fmt) {
   case HK_G17P_BLOCK_XFER_U8NORM_1:
   case HK_G17P_BLOCK_XFER_S8NORM_1:
   case HK_G17P_BLOCK_XFER_SRGBA8_1:
   case HK_G17P_BLOCK_XFER_U8NORM_2:
   case HK_G17P_BLOCK_XFER_S8NORM_2:
   case HK_G17P_BLOCK_XFER_SRGBA8_2:
   case HK_G17P_BLOCK_XFER_U8NORM_4:
   case HK_G17P_BLOCK_XFER_S8NORM_4:
   case HK_G17P_BLOCK_XFER_SRGBA8_4:
   case HK_G17P_BLOCK_XFER_RGB10A2:
   case HK_G17P_BLOCK_XFER_RG11B10F:
      /* IMGWBLK lane_class = 3 (0x75): 8-bit norm, RGB10A2, and R11G11B10F. */
      return (enum pipe_format)AIL_ISA_FORMAT_U8NORM;
   case HK_G17P_BLOCK_XFER_I8_1:
   case HK_G17P_BLOCK_XFER_I8_2:
   case HK_G17P_BLOCK_XFER_I8_4:
      /* IMGWBLK lane_class = 0 (0x55): 8-bit integer. */
      return (enum pipe_format)AIL_ISA_FORMAT_I8;
   case HK_G17P_BLOCK_XFER_F16_1:
   case HK_G17P_BLOCK_XFER_F16_2:
   case HK_G17P_BLOCK_XFER_F16_4:
   case HK_G17P_BLOCK_XFER_I16_1:
   case HK_G17P_BLOCK_XFER_I16_2:
   case HK_G17P_BLOCK_XFER_I16_4:
      /* IMGWBLK lane_class = 1 (0x15): 16-bit float or integer. */
      return (enum pipe_format)AIL_ISA_FORMAT_F16;
   case HK_G17P_BLOCK_XFER_F32_1:
   case HK_G17P_BLOCK_XFER_F32_2:
   case HK_G17P_BLOCK_XFER_F32_4:
   case HK_G17P_BLOCK_XFER_I32_1:
   case HK_G17P_BLOCK_XFER_I32_2:
   case HK_G17P_BLOCK_XFER_I32_4:
      /* IMGWBLK lane_class = 2 (0x35): 32-bit raw words. */
      return (enum pipe_format)AIL_ISA_FORMAT_I32;
   default:
      UNREACHABLE("invalid G17P block transfer format");
   }
}

static uint32_t
hk_g17p_block_xfer_tile_stride_B(enum hk_g17p_block_xfer_fmt fmt)
{
   switch (fmt) {
   case HK_G17P_BLOCK_XFER_F16_4:
   case HK_G17P_BLOCK_XFER_I16_4:
   case HK_G17P_BLOCK_XFER_F32_2:
   case HK_G17P_BLOCK_XFER_I32_2:
      return 8;
   case HK_G17P_BLOCK_XFER_F32_4:
   case HK_G17P_BLOCK_XFER_I32_4:
      return 16;
   default:
      return 4;
   }
}

static enum pipe_format
hk_g17p_block_xfer_nir_pipe_format(enum hk_g17p_block_xfer_fmt fmt,
                                   bool is_sint)
{
   switch (fmt) {
   case HK_G17P_BLOCK_XFER_U8NORM_1:
   case HK_G17P_BLOCK_XFER_SRGBA8_1:
      return PIPE_FORMAT_R8_UNORM;
   case HK_G17P_BLOCK_XFER_S8NORM_1:
      return PIPE_FORMAT_R8_SNORM;
   case HK_G17P_BLOCK_XFER_U8NORM_2:
   case HK_G17P_BLOCK_XFER_SRGBA8_2:
      return PIPE_FORMAT_R8G8_UNORM;
   case HK_G17P_BLOCK_XFER_S8NORM_2:
      return PIPE_FORMAT_R8G8_SNORM;
   case HK_G17P_BLOCK_XFER_U8NORM_4:
   case HK_G17P_BLOCK_XFER_SRGBA8_4:
      return PIPE_FORMAT_R8G8B8A8_UNORM;
   case HK_G17P_BLOCK_XFER_S8NORM_4:
      return PIPE_FORMAT_R8G8B8A8_SNORM;
   case HK_G17P_BLOCK_XFER_RGB10A2:
      return PIPE_FORMAT_R10G10B10A2_UNORM;
   case HK_G17P_BLOCK_XFER_RG11B10F:
      return PIPE_FORMAT_R11G11B10_FLOAT;
   case HK_G17P_BLOCK_XFER_F16_1:
      return PIPE_FORMAT_R16_FLOAT;
   case HK_G17P_BLOCK_XFER_F16_2:
      return PIPE_FORMAT_R16G16_FLOAT;
   case HK_G17P_BLOCK_XFER_F16_4:
      return PIPE_FORMAT_R16G16B16A16_FLOAT;
   case HK_G17P_BLOCK_XFER_F32_1:
      return PIPE_FORMAT_R32_FLOAT;
   case HK_G17P_BLOCK_XFER_F32_2:
      return PIPE_FORMAT_R32G32_FLOAT;
   case HK_G17P_BLOCK_XFER_F32_4:
      return PIPE_FORMAT_R32G32B32A32_FLOAT;
   case HK_G17P_BLOCK_XFER_I8_1:
      return is_sint ? PIPE_FORMAT_R8_SINT : PIPE_FORMAT_R8_UINT;
   case HK_G17P_BLOCK_XFER_I8_2:
      return is_sint ? PIPE_FORMAT_R8G8_SINT : PIPE_FORMAT_R8G8_UINT;
   case HK_G17P_BLOCK_XFER_I8_4:
      return is_sint ? PIPE_FORMAT_R8G8B8A8_SINT : PIPE_FORMAT_R8G8B8A8_UINT;
   case HK_G17P_BLOCK_XFER_I16_1:
      return is_sint ? PIPE_FORMAT_R16_SINT : PIPE_FORMAT_R16_UINT;
   case HK_G17P_BLOCK_XFER_I16_2:
      return is_sint ? PIPE_FORMAT_R16G16_SINT : PIPE_FORMAT_R16G16_UINT;
   case HK_G17P_BLOCK_XFER_I16_4:
      return is_sint ? PIPE_FORMAT_R16G16B16A16_SINT
                     : PIPE_FORMAT_R16G16B16A16_UINT;
   case HK_G17P_BLOCK_XFER_I32_1:
      return is_sint ? PIPE_FORMAT_R32_SINT : PIPE_FORMAT_R32_UINT;
   case HK_G17P_BLOCK_XFER_I32_2:
      return is_sint ? PIPE_FORMAT_R32G32_SINT : PIPE_FORMAT_R32G32_UINT;
   case HK_G17P_BLOCK_XFER_I32_4:
      return is_sint ? PIPE_FORMAT_R32G32B32A32_SINT
                     : PIPE_FORMAT_R32G32B32A32_UINT;
   default:
      UNREACHABLE("invalid G17P block transfer format");
   }
}

static void
hk_g17p_emit_block_xfer_store(nir_builder *b, enum hk_g17p_block_xfer_fmt fmt,
                              nir_def *val, nir_def *coord16)
{
   nir_def *sample1 = nir_imm_intN_t(b, 1, 16);
   switch (fmt) {
   case HK_G17P_BLOCK_XFER_U8NORM_1:
      nir_store_local_pixel_agx(
         b, nir_channel(b, val, 0), sample1, coord16, .base = 0,
         .write_mask = 0x1, .format = (enum pipe_format)AIL_ISA_FORMAT_U8NORM,
         .explicit_coord = true);
      break;
   case HK_G17P_BLOCK_XFER_S8NORM_1:
      nir_store_local_pixel_agx(
         b, nir_channel(b, val, 0), sample1, coord16, .base = 0,
         .write_mask = 0x1, .format = (enum pipe_format)AIL_ISA_FORMAT_S8NORM,
         .explicit_coord = true);
      break;
   case HK_G17P_BLOCK_XFER_SRGBA8_1:
      nir_store_local_pixel_agx(
         b, nir_channel(b, val, 0), sample1, coord16, .base = 0,
         .write_mask = 0x1, .format = (enum pipe_format)AIL_ISA_FORMAT_SRGBA8,
         .explicit_coord = true);
      break;
   case HK_G17P_BLOCK_XFER_U8NORM_2: {
      nir_def *w = nir_pack_format_agx(
         b, nir_trim_vector(b, val, 2),
         .format = (enum pipe_format)AIL_ISA_FORMAT_U8NORM);
      nir_store_local_pixel_agx(b, w, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   }
   case HK_G17P_BLOCK_XFER_S8NORM_2: {
      nir_def *w = nir_pack_format_agx(
         b, nir_trim_vector(b, val, 2),
         .format = (enum pipe_format)AIL_ISA_FORMAT_S8NORM);
      nir_store_local_pixel_agx(b, w, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   }
   case HK_G17P_BLOCK_XFER_SRGBA8_2: {
      nir_def *w = nir_pack_format_agx(
         b, nir_trim_vector(b, val, 2),
         .format = (enum pipe_format)AIL_ISA_FORMAT_SRGBA8);
      nir_store_local_pixel_agx(b, w, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   }
   case HK_G17P_BLOCK_XFER_U8NORM_4: {
      nir_def *w = nir_pack_format_agx(
         b, val, .format = (enum pipe_format)AIL_ISA_FORMAT_U8NORM);
      nir_store_local_pixel_agx(b, w, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   }
   case HK_G17P_BLOCK_XFER_S8NORM_4: {
      nir_def *w = nir_pack_format_agx(
         b, val, .format = (enum pipe_format)AIL_ISA_FORMAT_S8NORM);
      nir_store_local_pixel_agx(b, w, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   }
   case HK_G17P_BLOCK_XFER_SRGBA8_4: {
      nir_def *w = nir_pack_format_agx(
         b, val, .format = (enum pipe_format)AIL_ISA_FORMAT_SRGBA8);
      nir_store_local_pixel_agx(b, w, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   }
   case HK_G17P_BLOCK_XFER_RGB10A2: {
      nir_def *w = nir_pack_format_agx(
         b, val, .format = (enum pipe_format)AIL_ISA_FORMAT_RGB10A2);
      nir_store_local_pixel_agx(b, w, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   }
   case HK_G17P_BLOCK_XFER_RG11B10F: {
      nir_def *w = nir_pack_format_agx(
         b, nir_trim_vector(b, val, 3),
         .format = (enum pipe_format)AIL_ISA_FORMAT_RG11B10F);
      nir_store_local_pixel_agx(b, w, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   }
   case HK_G17P_BLOCK_XFER_F16_1: {
      nir_def *w = nir_u2u32(b, nir_f2f16(b, nir_channel(b, val, 0)));
      nir_store_local_pixel_agx(b, w, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   }
   case HK_G17P_BLOCK_XFER_F16_2: {
      nir_def *w = nir_pack_32_2x16_split(
         b, nir_f2f16(b, nir_channel(b, val, 0)),
         nir_f2f16(b, nir_channel(b, val, 1)));
      nir_store_local_pixel_agx(b, w, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   }
   case HK_G17P_BLOCK_XFER_F16_4: {
      nir_def *w0 = nir_pack_32_2x16_split(
         b, nir_f2f16(b, nir_channel(b, val, 0)),
         nir_f2f16(b, nir_channel(b, val, 1)));
      nir_def *w1 = nir_pack_32_2x16_split(
         b, nir_f2f16(b, nir_channel(b, val, 2)),
         nir_f2f16(b, nir_channel(b, val, 3)));
      nir_store_local_pixel_agx(b, w0, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      nir_store_local_pixel_agx(b, w1, sample1, coord16, .base = 4,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   }
   case HK_G17P_BLOCK_XFER_I8_1:
      nir_store_local_pixel_agx(b, nir_u2u16(b, nir_channel(b, val, 0)),
                                sample1, coord16, .base = 0, .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I8,
                                .explicit_coord = true);
      break;
   case HK_G17P_BLOCK_XFER_I8_2: {
      nir_def *w = nir_ior(
         b, nir_iand_imm(b, nir_channel(b, val, 0), 0xff),
         nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, val, 1), 0xff), 8));
      nir_store_local_pixel_agx(b, w, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   }
   case HK_G17P_BLOCK_XFER_I8_4: {
      nir_def *b0 = nir_iand_imm(b, nir_channel(b, val, 0), 0xff);
      nir_def *b1 =
         nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, val, 1), 0xff), 8);
      nir_def *b2 =
         nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, val, 2), 0xff), 16);
      nir_def *b3 =
         nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, val, 3), 0xff), 24);
      nir_def *w = nir_ior(b, nir_ior(b, b0, b1), nir_ior(b, b2, b3));
      nir_store_local_pixel_agx(b, w, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   }
   case HK_G17P_BLOCK_XFER_I16_1: {
      nir_def *w = nir_u2u32(b, nir_u2u16(b, nir_channel(b, val, 0)));
      nir_store_local_pixel_agx(b, w, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   }
   case HK_G17P_BLOCK_XFER_I16_2: {
      nir_def *w = nir_pack_32_2x16_split(
         b, nir_u2u16(b, nir_channel(b, val, 0)),
         nir_u2u16(b, nir_channel(b, val, 1)));
      nir_store_local_pixel_agx(b, w, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   }
   case HK_G17P_BLOCK_XFER_I16_4: {
      nir_def *w0 = nir_pack_32_2x16_split(
         b, nir_u2u16(b, nir_channel(b, val, 0)),
         nir_u2u16(b, nir_channel(b, val, 1)));
      nir_def *w1 = nir_pack_32_2x16_split(
         b, nir_u2u16(b, nir_channel(b, val, 2)),
         nir_u2u16(b, nir_channel(b, val, 3)));
      nir_store_local_pixel_agx(b, w0, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      nir_store_local_pixel_agx(b, w1, sample1, coord16, .base = 4,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   }
   case HK_G17P_BLOCK_XFER_F32_1:
   case HK_G17P_BLOCK_XFER_I32_1:
      nir_store_local_pixel_agx(b, nir_channel(b, val, 0), sample1, coord16,
                                .base = 0, .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   case HK_G17P_BLOCK_XFER_F32_2:
   case HK_G17P_BLOCK_XFER_I32_2:
      for (unsigned w = 0; w < 2; ++w) {
         nir_store_local_pixel_agx(
            b, nir_channel(b, val, w), sample1, coord16, .base = w * 4,
            .write_mask = 0x1, .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
            .explicit_coord = true);
      }
      break;
   case HK_G17P_BLOCK_XFER_F32_4:
   case HK_G17P_BLOCK_XFER_I32_4:
      for (unsigned w = 0; w < 4; ++w) {
         nir_store_local_pixel_agx(
            b, nir_channel(b, val, w), sample1, coord16, .base = w * 4,
            .write_mask = 0x1, .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
            .explicit_coord = true);
      }
      break;
   default:
      UNREACHABLE("invalid G17P block transfer format");
   }
}

/*
 * MSAA resolve into losslessly compressed native AGX3B (Gen9/HAL200) 2D and
 * 2D-array destinations through the 32x32 compute imageblock and compressed PBE
 * block store (imgwblk).
 *
 * Replaces per-slice VDM+TA+3D graphics resolve passes for 2x/4x MSAA
 * compressed or uncompressed sources across AVERAGE, MIN, MAX, and SAMPLE_ZERO
 * modes while reading compressed MSAA payloads via txf_ms and writing
 * compressed 1x payloads through imgwblk.
 */
enum hk_g17p_block_resolve_op {
   HK_G17P_BLOCK_RESOLVE_AVERAGE = 0,
   HK_G17P_BLOCK_RESOLVE_MIN = 1,
   HK_G17P_BLOCK_RESOLVE_MAX = 2,
   HK_G17P_BLOCK_RESOLVE_SAMPLE_ZERO = 3,
};

#define HK_G17P_BLOCK_RESOLVE_FLAG_EXACT_TILE BITFIELD_BIT(0)
#define HK_G17P_BLOCK_RESOLVE_FLAG_IS_INT     BITFIELD_BIT(1)
#define HK_G17P_BLOCK_RESOLVE_FLAG_IS_SINT    BITFIELD_BIT(2)

struct hk_g17p_block_resolve_image_key {
   enum hk_meta_object_key_type key_type;
   uint8_t fmt;
   uint8_t samples;
   uint8_t resolve_op;
   uint8_t flags;
};
static_assert(sizeof(struct hk_g17p_block_resolve_image_key) == 8,
              "G17P block resolve key must have no implicit padding");

struct hk_g17p_block_resolve_image_push {
   uint32_t src_x0;
   uint32_t src_y0;
   uint32_t dst_x0;
   uint32_t dst_y0;
   uint32_t width;
   uint32_t height;
};
static_assert(sizeof(struct hk_g17p_block_resolve_image_push) == 24,
              "G17P block resolve push data must be tightly packed");

#define g17p_block_resolve_push(b, field)                                      \
   nir_load_push_constant(                                                     \
      b, 1,                                                                    \
      sizeof(((struct hk_g17p_block_resolve_image_push *)0)->field) * 8,       \
      nir_imm_int(b, offsetof(struct hk_g17p_block_resolve_image_push, field)))

static nir_shader *
build_g17p_block_resolve_image_shader(
   const struct hk_g17p_block_resolve_image_key *key)
{
   nir_builder build = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "hk-g17p-block-resolve-image");
   nir_builder *b = &build;
   b->shader->info.workgroup_size[0] = HK_G17P_BLOCK_MIP_WG;
   b->shader->info.workgroup_size[1] = HK_G17P_BLOCK_MIP_WG;
   b->shader->info.workgroup_size[2] = 1;

   const enum hk_g17p_block_xfer_fmt fmt =
      (enum hk_g17p_block_xfer_fmt)key->fmt;
   const bool exact_tile =
      (key->flags & HK_G17P_BLOCK_RESOLVE_FLAG_EXACT_TILE) != 0;
   const bool is_int = (key->flags & HK_G17P_BLOCK_RESOLVE_FLAG_IS_INT) != 0;
   const bool is_sint = (key->flags & HK_G17P_BLOCK_RESOLVE_FLAG_IS_SINT) != 0;
   const enum glsl_base_type base_type =
      is_int ? (is_sint ? GLSL_TYPE_INT : GLSL_TYPE_UINT) : GLSL_TYPE_FLOAT;
   const enum pipe_format dst_p_format =
      hk_g17p_block_xfer_nir_pipe_format(fmt, is_sint);
   const enum pipe_format imgwblk_fmt = hk_g17p_block_xfer_imgwblk_format(fmt);
   const uint32_t tile_stride_B = hk_g17p_block_xfer_tile_stride_B(fmt);

   nir_variable *src_tex = nir_variable_create(
      b->shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_MS, false, false, base_type),
      "source");
   src_tex->data.descriptor_set = 0;
   src_tex->data.binding = 0;

   nir_variable *dst_img = nir_variable_create(
      b->shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, base_type), "dest");
   dst_img->data.descriptor_set = 0;
   dst_img->data.binding = 1;
   dst_img->data.image.format = dst_p_format;
   dst_img->data.access = ACCESS_NON_READABLE;

   nir_def *lid = nir_trim_vector(b, nir_load_local_invocation_id(b), 2);
   nir_def *lid_x = nir_channel(b, lid, 0);
   nir_def *lid_y = nir_channel(b, lid, 1);
   nir_def *wg = nir_trim_vector(b, nir_load_workgroup_id(b), 2);
   nir_def *tile_x = nir_ishl_imm(b, nir_channel(b, wg, 0), 5);
   nir_def *tile_y = nir_ishl_imm(b, nir_channel(b, wg, 1), 5);

   nir_def *src_x0 = g17p_block_resolve_push(b, src_x0);
   nir_def *src_y0 = g17p_block_resolve_push(b, src_y0);
   nir_def *max_x =
      exact_tile ? NULL : nir_iadd_imm(b, g17p_block_resolve_push(b, width), -1);
   nir_def *max_y =
      exact_tile ? NULL
                 : nir_iadd_imm(b, g17p_block_resolve_push(b, height), -1);

   const unsigned samples = key->samples;
   const unsigned fetch_samples =
      (key->resolve_op == HK_G17P_BLOCK_RESOLVE_SAMPLE_ZERO) ? 1u : samples;
   /* Keep at most four concurrent txf_ms fetches live per thread to hide
    * texture latency without inflating register pressure. */
   const unsigned batch = (fetch_samples == 1u) ? 4u : (fetch_samples == 2u ? 2u : 1u);
   const unsigned oxs[4] = { 0, HK_G17P_BLOCK_MIP_WG, 0, HK_G17P_BLOCK_MIP_WG };
   const unsigned oys[4] = { 0, 0, HK_G17P_BLOCK_MIP_WG, HK_G17P_BLOCK_MIP_WG };

   for (unsigned base = 0; base < 4; base += batch) {
      nir_def *fetched[4][4];
      nir_def *coords[4];
      for (unsigned p = 0; p < batch; ++p) {
         const unsigned idx = base + p;
         nir_def *lx = nir_iadd_imm(b, lid_x, oxs[idx]);
         nir_def *ly = nir_iadd_imm(b, lid_y, oys[idx]);
         nir_def *dx = nir_iadd(b, tile_x, lx);
         nir_def *dy = nir_iadd(b, tile_y, ly);
         if (!exact_tile) {
            dx = nir_umin(b, dx, max_x);
            dy = nir_umin(b, dy, max_y);
         }
         nir_def *tcoord =
            nir_vec2(b, nir_iadd(b, src_x0, dx), nir_iadd(b, src_y0, dy));
         for (unsigned s = 0; s < fetch_samples; ++s) {
            fetched[p][s] = nir_txf_ms(
               b, tcoord, nir_imm_int(b, s),
               .texture_deref = nir_build_deref_var(b, src_tex));
            /* hk_g17p_block_xfer_format_info() excludes scaled formats. */
            nir_def_as_tex(fetched[p][s])->backend_flags =
               AGX_TEXTURE_FLAG_NO_CLAMP | HK_TEXTURE_FLAG_NO_SCALED;
         }
         coords[p] = nir_u2u16(b, nir_vec2(b, lx, ly));
      }

      for (unsigned p = 0; p < batch; ++p) {
         nir_def *val = fetched[p][0];
         for (unsigned s = 1; s < fetch_samples; ++s) {
            switch (key->resolve_op) {
            case HK_G17P_BLOCK_RESOLVE_AVERAGE:
               val = nir_fadd(b, val, fetched[p][s]);
               break;
            case HK_G17P_BLOCK_RESOLVE_MIN:
               if (!is_int)
                  val = nir_fmin(b, val, fetched[p][s]);
               else if (is_sint)
                  val = nir_imin(b, val, fetched[p][s]);
               else
                  val = nir_umin(b, val, fetched[p][s]);
               break;
            case HK_G17P_BLOCK_RESOLVE_MAX:
               if (!is_int)
                  val = nir_fmax(b, val, fetched[p][s]);
               else if (is_sint)
                  val = nir_imax(b, val, fetched[p][s]);
               else
                  val = nir_umax(b, val, fetched[p][s]);
               break;
            default:
               UNREACHABLE("unexpected G17P block resolve op");
            }
         }
         if (key->resolve_op == HK_G17P_BLOCK_RESOLVE_AVERAGE)
            val = nir_fmul_imm(b, val, 1.0 / (double)samples);

         hk_g17p_emit_block_xfer_store(b, fmt, val, coords[p]);
      }
   }

   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP);

   nir_push_if(b, nir_ieq_imm(b, nir_ior(b, lid_x, lid_y), 0));
   {
      nir_def *origin = nir_vec2(
         b, nir_iadd(b, g17p_block_resolve_push(b, dst_x0), tile_x),
         nir_iadd(b, g17p_block_resolve_push(b, dst_y0), tile_y));
      nir_image_deref_store_block_agx(
         b, &nir_build_deref_var(b, dst_img)->def, nir_imm_int(b, 0), origin,
         .format = imgwblk_fmt, .image_dim = GLSL_SAMPLER_DIM_2D,
         .image_array = false, .explicit_coord = true);
   }
   nir_pop_if(b, NULL);

   b->shader->info.cs.image_block_size_per_thread_agx = tile_stride_B;
   return b->shader;
}

#undef g17p_block_resolve_push

static VkResult
hk_g17p_block_resolve_image_pipeline(
   struct hk_device *dev, const struct hk_g17p_block_resolve_image_key *key,
   VkPipelineLayout *layout_out, VkPipeline *pipeline_out)
{
   const VkDescriptorSetLayoutBinding bindings[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   };
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(struct hk_g17p_block_resolve_image_push),
   };
   static const char layout_key[] = "hk-g17p-block-resolve-image-layout";

   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, &set_info, &push_range, layout_key,
      sizeof(layout_key), layout_out);
   if (unlikely(result != VK_SUCCESS))
      return result;

   VkPipeline cached = vk_meta_lookup_pipeline(&dev->meta, key, sizeof(*key));
   if (cached != VK_NULL_HANDLE) {
      *pipeline_out = cached;
      return VK_SUCCESS;
   }

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_g17p_block_resolve_image_shader(key),
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_info,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *layout_out,
   };

   result = vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &info, key,
                                            sizeof(*key), pipeline_out);
   ralloc_free(nir_info.nir);
   return result;
}

static bool
hk_g17p_block_resolve_parse_mode(const VkResolveImageInfo2 *info, bool is_int,
                                 enum hk_g17p_block_resolve_op *op_out,
                                 bool *skip_transfer_out)
{
   enum hk_g17p_block_resolve_op op =
      is_int ? HK_G17P_BLOCK_RESOLVE_SAMPLE_ZERO
             : HK_G17P_BLOCK_RESOLVE_AVERAGE;
   bool skip_transfer = false;

   const VkResolveImageModeInfoKHR *mode_info =
      vk_find_struct_const(info->pNext, RESOLVE_IMAGE_MODE_INFO_KHR);
   if (mode_info != NULL) {
      if (mode_info->flags & ~VK_RESOLVE_IMAGE_SKIP_TRANSFER_FUNCTION_BIT_KHR)
         return false;
      skip_transfer =
         (mode_info->flags & VK_RESOLVE_IMAGE_SKIP_TRANSFER_FUNCTION_BIT_KHR) !=
         0;
      switch (mode_info->resolveMode) {
      case VK_RESOLVE_MODE_AVERAGE_BIT:
         if (is_int)
            return false;
         op = HK_G17P_BLOCK_RESOLVE_AVERAGE;
         break;
      case VK_RESOLVE_MODE_MIN_BIT:
         op = HK_G17P_BLOCK_RESOLVE_MIN;
         break;
      case VK_RESOLVE_MODE_MAX_BIT:
         op = HK_G17P_BLOCK_RESOLVE_MAX;
         break;
      case VK_RESOLVE_MODE_SAMPLE_ZERO_BIT:
         op = HK_G17P_BLOCK_RESOLVE_SAMPLE_ZERO;
         break;
      default:
         return false;
      }
   }

   *op_out = op;
   *skip_transfer_out = skip_transfer;
   return true;
}

static bool
hk_g17p_block_resolve_image_supported(const struct hk_device *dev,
                                      const struct hk_image *src,
                                      const struct hk_image *dst,
                                      const VkResolveImageInfo2 *info)
{
   if (!agx_chip_native_agx3(dev->dev.chip) || info->regionCount == 0 ||
       info->regionCount > 256 || src == dst ||
       src->vk.image_type != VK_IMAGE_TYPE_2D ||
       dst->vk.image_type != VK_IMAGE_TYPE_2D ||
       (src->vk.samples != VK_SAMPLE_COUNT_2_BIT &&
        src->vk.samples != VK_SAMPLE_COUNT_4_BIT) ||
       dst->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       src->plane_count != 1 || dst->plane_count != 1 ||
       src->planes[0].sparse_map || dst->planes[0].sparse_map ||
       (src->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) ||
       (dst->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) ||
       (dst->g17p_storage_decomp &&
        p_atomic_read(&dst->g17p_storage_demoted)) ||
       src->vk.format != dst->vk.format ||
       vk_format_is_depth_or_stencil(src->vk.format) ||
       vk_format_is_block_compressed(src->vk.format) ||
       !hk_g17p_transfer_src_layout_supported(info->srcImageLayout) ||
       !hk_g17p_transfer_dst_layout_supported(info->dstImageLayout))
      return false;

   const struct ail_layout *src_layout = &src->planes[0].layout;
   const struct ail_layout *dst_layout = &dst->planes[0].layout;
   if (src_layout->tiling != AIL_TILING_GPU ||
       dst_layout->tiling != AIL_TILING_GPU || !dst_layout->compressed ||
       dst_layout->policy == AIL_LAYOUT_POLICY_M5)
      return false;

   struct hk_g17p_block_xfer_format_desc fmt_desc;
   if (!hk_g17p_block_xfer_format_info(dst->vk.format, &fmt_desc))
      return false;

   enum hk_g17p_block_resolve_op resolve_op;
   bool skip_transfer = false;
   if (!hk_g17p_block_resolve_parse_mode(info, fmt_desc.is_int, &resolve_op,
                                         &skip_transfer))
      return false;

   const VkFormat effective_fmt =
      skip_transfer ? vk_format_srgb_to_linear(dst->vk.format)
                    : dst->vk.format;
   if (!hk_g17p_block_xfer_format_info(effective_fmt, &fmt_desc) ||
       !ail_is_view_compatible(src_layout,
                               hk_format_to_pipe_format(effective_fmt)) ||
       !ail_is_view_compatible(dst_layout,
                               hk_format_to_pipe_format(
                                  fmt_desc.pbe_view_format)))
      return false;

   const uint64_t src_base = hk_image_base_address(src, 0);
   const uint64_t dst_base = hk_image_base_address(dst, 0);
   if (!src_base || !dst_base || (src_base & 0xfu) != 0 ||
       (src_layout->compressed &&
        ((src_base + src_layout->metadata_offset_B) & 0xfu) != 0) ||
       (dst_base & 0xfu) != 0 ||
       ((dst_base + dst_layout->metadata_offset_B) & 0xfu) != 0 ||
       __atomic_load_n(&src->has_va_alias, __ATOMIC_SEQ_CST) != 0 ||
       __atomic_load_n(&dst->has_va_alias, __ATOMIC_SEQ_CST) != 0 ||
       hk_g17p_va_ranges_overlap(src_base, src_layout->size_B, dst_base,
                                 dst_layout->size_B))
      return false;

   const uint32_t max_gx =
      dev->vk.physical->properties.maxComputeWorkGroupCount[0];
   const uint32_t max_gy =
      dev->vk.physical->properties.maxComputeWorkGroupCount[1];
   if (!max_gx || !max_gy)
      return false;

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageResolve2 *region = &info->pRegions[r];
      if (region->srcSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          region->dstSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          region->srcSubresource.mipLevel >= src->vk.mip_levels ||
          region->dstSubresource.mipLevel >= dst->vk.mip_levels ||
          region->srcOffset.x < 0 || region->srcOffset.y < 0 ||
          region->srcOffset.z != 0 || region->dstOffset.x < 0 ||
          region->dstOffset.y < 0 || region->dstOffset.z != 0 ||
          region->extent.width == 0 || region->extent.height == 0 ||
          region->extent.depth != 1)
         return false;

      const uint32_t src_level = region->srcSubresource.mipLevel;
      const uint32_t dst_level = region->dstSubresource.mipLevel;
      if (!ail_is_level_logically_compressed(dst_layout, dst_level))
         return false;

      const uint32_t src_mip_w = u_minify(src_layout->width_px, src_level);
      const uint32_t src_mip_h = u_minify(src_layout->height_px, src_level);
      const uint32_t dst_mip_w = u_minify(dst_layout->width_px, dst_level);
      const uint32_t dst_mip_h = u_minify(dst_layout->height_px, dst_level);
      if ((uint32_t)region->srcOffset.x > src_mip_w ||
          region->extent.width > src_mip_w - (uint32_t)region->srcOffset.x ||
          (uint32_t)region->srcOffset.y > src_mip_h ||
          region->extent.height > src_mip_h - (uint32_t)region->srcOffset.y ||
          !hk_g17p_block_upload_region_aligned(
             dst_mip_w, dst_mip_h, region->dstOffset.x, region->dstOffset.y,
             region->extent.width, region->extent.height))
         return false;

      if (DIV_ROUND_UP(region->extent.width, HK_G17P_BLOCK_MIP_TILE) > max_gx ||
          DIV_ROUND_UP(region->extent.height, HK_G17P_BLOCK_MIP_TILE) > max_gy)
         return false;

      const uint32_t src_layers = vk_image_subresource_layer_count(
         &src->vk, &region->srcSubresource);
      const uint32_t dst_layers = vk_image_subresource_layer_count(
         &dst->vk, &region->dstSubresource);
      const uint32_t src_first = region->srcSubresource.baseArrayLayer;
      const uint32_t dst_first = region->dstSubresource.baseArrayLayer;
      if (!src_layers || src_layers != dst_layers ||
          src_first > src->vk.array_layers ||
          src_layers > src->vk.array_layers - src_first ||
          dst_first > dst->vk.array_layers ||
          dst_layers > dst->vk.array_layers - dst_first)
         return false;

      if ((src_first > 0 || src_layers > 1) &&
          (!src_layout->layer_stride_B ||
           (src_layout->layer_stride_B & 0xfu) != 0 ||
           (src_layout->compressed &&
            (!src_layout->compression_layer_stride_B ||
             (src_layout->compression_layer_stride_B & 0xfu) != 0))))
         return false;
      if ((dst_first > 0 || dst_layers > 1) &&
          (!dst_layout->layer_stride_B ||
           (dst_layout->layer_stride_B & 0xfu) != 0 ||
           !dst_layout->compression_layer_stride_B ||
           (dst_layout->compression_layer_stride_B & 0xfu) != 0))
         return false;

      const struct hk_g17p_block_tile_rect cur_rect = {
         .level = dst_level,
         .base_layer = dst_first,
         .layer_count = dst_layers,
         .x0 = (uint32_t)region->dstOffset.x,
         .y0 = (uint32_t)region->dstOffset.y,
         .width = region->extent.width,
         .height = region->extent.height,
      };
      for (uint32_t p = 0; p < r; ++p) {
         const VkImageResolve2 *pr = &info->pRegions[p];
         const struct hk_g17p_block_tile_rect prev_rect = {
            .level = pr->dstSubresource.mipLevel,
            .base_layer = pr->dstSubresource.baseArrayLayer,
            .layer_count = vk_image_subresource_layer_count(
               &dst->vk, &pr->dstSubresource),
            .x0 = (uint32_t)pr->dstOffset.x,
            .y0 = (uint32_t)pr->dstOffset.y,
            .width = pr->extent.width,
            .height = pr->extent.height,
         };
         if (hk_g17p_block_tile_rects_overlap(&cur_rect, &prev_rect))
            return false;
      }
   }

   return true;
}

static void
hk_g17p_block_resolve_image(struct hk_cmd_buffer *cmd, struct hk_image *src,
                            struct hk_image *dst,
                            const VkResolveImageInfo2 *info)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkCommandBuffer handle = vk_command_buffer_to_handle(&cmd->vk);
   const struct ail_layout *src_layout = &src->planes[0].layout;
   const struct ail_layout *dst_layout = &dst->planes[0].layout;

   struct hk_g17p_block_xfer_format_desc fmt_desc;
   ASSERTED const bool base_ok =
      hk_g17p_block_xfer_format_info(dst->vk.format, &fmt_desc);
   assert(base_ok);

   enum hk_g17p_block_resolve_op resolve_op;
   bool skip_transfer = false;
   ASSERTED const bool mode_ok = hk_g17p_block_resolve_parse_mode(
      info, fmt_desc.is_int, &resolve_op, &skip_transfer);
   assert(mode_ok);

   const VkFormat src_view_fmt =
      skip_transfer ? vk_format_srgb_to_linear(dst->vk.format)
                    : dst->vk.format;
   ASSERTED const bool fmt_ok =
      hk_g17p_block_xfer_format_info(src_view_fmt, &fmt_desc);
   assert(fmt_ok);

   const uint64_t src_base = hk_image_base_address(src, 0);
   const uint64_t dst_base = hk_image_base_address(dst, 0);
   VkPipeline bound_pipeline = VK_NULL_HANDLE;
   VkPipelineLayout layout = VK_NULL_HANDLE;

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageResolve2 *region = &info->pRegions[r];
      const uint32_t src_level = region->srcSubresource.mipLevel;
      const uint32_t dst_level = region->dstSubresource.mipLevel;
      const bool exact_tile =
         (region->extent.width & 31u) == 0 && (region->extent.height & 31u) == 0;
      const struct hk_g17p_block_resolve_image_key key = {
         .key_type = HK_META_OBJECT_KEY_G17P_BLOCK_RESOLVE_IMAGE,
         .fmt = (uint8_t)fmt_desc.fmt,
         .samples = (uint8_t)src->vk.samples,
         .resolve_op = (uint8_t)resolve_op,
         .flags = (exact_tile ? HK_G17P_BLOCK_RESOLVE_FLAG_EXACT_TILE : 0) |
                  (fmt_desc.is_int ? HK_G17P_BLOCK_RESOLVE_FLAG_IS_INT : 0) |
                  (fmt_desc.is_sint ? HK_G17P_BLOCK_RESOLVE_FLAG_IS_SINT : 0),
      };
      VkPipeline pipeline;
      VkResult result =
         hk_g17p_block_resolve_image_pipeline(dev, &key, &layout, &pipeline);
      if (unlikely(result != VK_SUCCESS)) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return;
      }
      if (pipeline != bound_pipeline) {
         disp->CmdBindPipeline(handle, VK_PIPELINE_BIND_POINT_COMPUTE,
                               pipeline);
         bound_pipeline = pipeline;
      }

      const uint32_t layers = vk_image_subresource_layer_count(
         &src->vk, &region->srcSubresource);
      const uint32_t gx =
         DIV_ROUND_UP(region->extent.width, HK_G17P_BLOCK_MIP_TILE);
      const uint32_t gy =
         DIV_ROUND_UP(region->extent.height, HK_G17P_BLOCK_MIP_TILE);

      for (uint32_t l = 0; l < layers; ++l) {
         const uint32_t src_layer = region->srcSubresource.baseArrayLayer + l;
         const uint32_t dst_layer = region->dstSubresource.baseArrayLayer + l;

         VkImageView src_view, dst_view;
         const VkImageViewUsageCreateInfo src_view_usage = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
         };
         const VkImageViewCreateInfo src_view_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
            .pNext = &src_view_usage,
            .image = hk_image_to_handle(src),
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = src_view_fmt,
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .baseMipLevel = src_level,
               .levelCount = 1,
               .baseArrayLayer = src_layer,
               .layerCount = 1,
            },
         };
         result = vk_meta_create_image_view(&cmd->vk, &dev->meta,
                                            &src_view_info, &src_view);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }

         const VkImageViewUsageCreateInfo dst_view_usage = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            .usage = VK_IMAGE_USAGE_STORAGE_BIT,
         };
         const VkImageViewCreateInfo dst_view_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
            .pNext = &dst_view_usage,
            .image = hk_image_to_handle(dst),
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = fmt_desc.pbe_view_format,
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .baseMipLevel = dst_level,
               .levelCount = 1,
               .baseArrayLayer = dst_layer,
               .layerCount = 1,
            },
         };
         result = vk_meta_create_image_view(&cmd->vk, &dev->meta,
                                            &dst_view_info, &dst_view);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }

         const VkDescriptorImageInfo src_info = {
            .imageLayout = info->srcImageLayout,
            .imageView = src_view,
         };
         const VkDescriptorImageInfo dst_info = {
            .imageLayout = info->dstImageLayout,
            .imageView = dst_view,
         };
         const VkWriteDescriptorSet writes[2] = {
            {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstBinding = 0,
               .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
               .descriptorCount = 1,
               .pImageInfo = &src_info,
            },
            {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstBinding = 1,
               .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
               .descriptorCount = 1,
               .pImageInfo = &dst_info,
            },
         };
         disp->CmdPushDescriptorSetKHR(handle, VK_PIPELINE_BIND_POINT_COMPUTE,
                                       layout, 0, ARRAY_SIZE(writes), writes);
         if (vk_command_buffer_has_error(&cmd->vk))
            return;

         const struct hk_g17p_block_resolve_image_push push = {
            .src_x0 = (uint32_t)region->srcOffset.x,
            .src_y0 = (uint32_t)region->srcOffset.y,
            .dst_x0 = (uint32_t)region->dstOffset.x,
            .dst_y0 = (uint32_t)region->dstOffset.y,
            .width = region->extent.width,
            .height = region->extent.height,
         };
         disp->CmdPushConstants(handle, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                sizeof(push), &push);

         hk_meta_reserve_compute_attachment_pair(cmd, src_base,
                                                 src_layout->size_B, dst_base,
                                                 dst_layout->size_B);
         disp->CmdDispatch(handle, gx, gy, 1);
         if (vk_command_buffer_has_error(&cmd->vk))
            return;
         hk_meta_record_compute_attachment_pair(cmd, src_base,
                                                src_layout->size_B, dst_base,
                                                dst_layout->size_B);
         if (dst->g17p_storage_decomp) {
            hk_g17p_storage_cmd_mark_dirty(cmd, dst, dst_level, 1, dst_layer,
                                           1);
         }
      }
   }
}

/*
 * General scaled, filtered, format-converting, and X/Y-flipped 2D / 2D-array
 * color blits into losslessly compressed native AGX3B (Gen9/HAL200)
 * destinations through the 32x32 compute imageblock and compressed PBE block
 * store (imgwblk).
 *
 * Replaces per-slice VDM+TA+3D graphics render passes for DRS upscales/
 * downscales, cross-format / sRGB blits, non-RGBA8 1:1 blits, bloom/post-fx
 * chains, and multi-layer array blits while keeping the destination
 * compressed in DRAM.
 */
struct hk_g17p_block_blit_image_key {
   enum hk_meta_object_key_type key_type;
   uint8_t fmt;
   uint8_t exact_tile;
   uint8_t filter_linear;
   uint8_t pad;
};
static_assert(sizeof(struct hk_g17p_block_blit_image_key) == 8,
              "G17P block blit key must have no implicit padding");

struct hk_g17p_block_blit_sampler_key {
   enum hk_meta_object_key_type key_type;
   uint32_t filter;
};
static_assert(sizeof(struct hk_g17p_block_blit_sampler_key) == 8,
              "G17P block blit sampler key must have no implicit padding");

struct hk_g17p_block_blit_image_push {
   float x_off;
   float y_off;
   float x_scale;
   float y_scale;
   uint32_t dst_x0;
   uint32_t dst_y0;
   uint32_t width;
   uint32_t height;
};
static_assert(sizeof(struct hk_g17p_block_blit_image_push) == 32,
              "G17P block blit push data must be tightly packed");

#define g17p_block_blit_push(b, field)                                         \
   nir_load_push_constant(                                                     \
      b, 1, sizeof(((struct hk_g17p_block_blit_image_push *)0)->field) * 8,    \
      nir_imm_int(b, offsetof(struct hk_g17p_block_blit_image_push, field)))

static nir_shader *
build_g17p_block_blit_image_shader(
   const struct hk_g17p_block_blit_image_key *key)
{
   nir_builder build = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "hk-g17p-block-blit-image");
   nir_builder *b = &build;
   b->shader->info.workgroup_size[0] = HK_G17P_BLOCK_MIP_WG;
   b->shader->info.workgroup_size[1] = HK_G17P_BLOCK_MIP_WG;
   b->shader->info.workgroup_size[2] = 1;

   const enum hk_g17p_block_xfer_fmt fmt =
      (enum hk_g17p_block_xfer_fmt)key->fmt;
   const bool exact_tile = key->exact_tile != 0;
   const enum pipe_format dst_p_format =
      hk_g17p_block_xfer_nir_pipe_format(fmt, false);
   const enum pipe_format imgwblk_fmt = hk_g17p_block_xfer_imgwblk_format(fmt);
   const uint32_t tile_stride_B = hk_g17p_block_xfer_tile_stride_B(fmt);

   nir_variable *src_tex = nir_variable_create(
      b->shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "source");
   src_tex->data.descriptor_set = 0;
   src_tex->data.binding = 0;

   nir_variable *dst_img = nir_variable_create(
      b->shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT), "dest");
   dst_img->data.descriptor_set = 0;
   dst_img->data.binding = 1;
   dst_img->data.image.format = dst_p_format;
   dst_img->data.access = ACCESS_NON_READABLE;

   nir_def *lid = nir_trim_vector(b, nir_load_local_invocation_id(b), 2);
   nir_def *lid_x = nir_channel(b, lid, 0);
   nir_def *lid_y = nir_channel(b, lid, 1);
   nir_def *wg = nir_trim_vector(b, nir_load_workgroup_id(b), 2);
   nir_def *tile_x = nir_ishl_imm(b, nir_channel(b, wg, 0), 5);
   nir_def *tile_y = nir_ishl_imm(b, nir_channel(b, wg, 1), 5);

   nir_def *x_off = g17p_block_blit_push(b, x_off);
   nir_def *y_off = g17p_block_blit_push(b, y_off);
   nir_def *x_scale = g17p_block_blit_push(b, x_scale);
   nir_def *y_scale = g17p_block_blit_push(b, y_scale);
   nir_def *dst_x0 = g17p_block_blit_push(b, dst_x0);
   nir_def *dst_y0 = g17p_block_blit_push(b, dst_y0);
   nir_def *max_x =
      exact_tile ? NULL : nir_iadd_imm(b, g17p_block_blit_push(b, width), -1);
   nir_def *max_y =
      exact_tile ? NULL : nir_iadd_imm(b, g17p_block_blit_push(b, height), -1);
   nir_def *lod0 = nir_imm_float(b, 0.0f);

   /* Issue all four texture samples before the first imageblock store to hide
    * texture latency across the 32x32 tile. */
   nir_def *texels[4];
   nir_def *coords[4];
   unsigned idx = 0;
   for (unsigned oy = 0; oy < HK_G17P_BLOCK_MIP_TILE;
        oy += HK_G17P_BLOCK_MIP_WG) {
      nir_def *ly = nir_iadd_imm(b, lid_y, oy);
      nir_def *dy = nir_iadd(b, tile_y, ly);
      if (!exact_tile)
         dy = nir_umin(b, dy, max_y);
      nir_def *fy = nir_fadd_imm(b, nir_u2f32(b, nir_iadd(b, dst_y0, dy)), 0.5);
      nir_def *v = nir_ffma_weak(b, fy, y_scale, y_off);

      for (unsigned ox = 0; ox < HK_G17P_BLOCK_MIP_TILE;
           ox += HK_G17P_BLOCK_MIP_WG) {
         nir_def *lx = nir_iadd_imm(b, lid_x, ox);
         nir_def *dx = nir_iadd(b, tile_x, lx);
         if (!exact_tile)
            dx = nir_umin(b, dx, max_x);
         nir_def *fx =
            nir_fadd_imm(b, nir_u2f32(b, nir_iadd(b, dst_x0, dx)), 0.5);
         nir_def *u = nir_ffma_weak(b, fx, x_scale, x_off);

         nir_deref_instr *d = nir_build_deref_var(b, src_tex);
         texels[idx] =
            nir_tex(b, nir_vec2(b, u, v), .lod = lod0, .texture_deref = d,
                    .sampler_deref = d);
         /* hk_g17p_block_blit_image_supported() rejects scaled formats,
          * src_view is a single-level single-layer 2D view, and binding 0
          * carries an immutable CLAMP_TO_EDGE sampler with zero LOD bias. */
         nir_def_as_tex(texels[idx])->backend_flags =
            AGX_TEXTURE_FLAG_NO_CLAMP | HK_TEXTURE_FLAG_NO_SCALED;
         coords[idx] = nir_u2u16(b, nir_vec2(b, lx, ly));
         ++idx;
      }
   }

   for (unsigned i = 0; i < 4; ++i)
      hk_g17p_emit_block_xfer_store(b, fmt, texels[i], coords[i]);

   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP);

   nir_push_if(b, nir_ieq_imm(b, nir_ior(b, lid_x, lid_y), 0));
   {
      nir_def *origin =
         nir_vec2(b, nir_iadd(b, dst_x0, tile_x), nir_iadd(b, dst_y0, tile_y));
      nir_image_deref_store_block_agx(
         b, &nir_build_deref_var(b, dst_img)->def, nir_imm_int(b, 0), origin,
         .format = imgwblk_fmt, .image_dim = GLSL_SAMPLER_DIM_2D,
         .image_array = false, .explicit_coord = true);
   }
   nir_pop_if(b, NULL);

   b->shader->info.cs.image_block_size_per_thread_agx = tile_stride_B;
   return b->shader;
}

#undef g17p_block_blit_push

static VkResult
hk_g17p_block_blit_sampler(struct hk_device *dev, VkFilter filter,
                           VkSampler *sampler_out)
{
   const struct hk_g17p_block_blit_sampler_key key = {
      .key_type = HK_META_OBJECT_KEY_G17P_BLOCK_BLIT_IMAGE,
      .filter = (uint32_t)filter,
   };
   VkSampler cached = vk_meta_lookup_sampler(&dev->meta, &key, sizeof(key));
   if (cached != VK_NULL_HANDLE) {
      *sampler_out = cached;
      return VK_SUCCESS;
   }

   const VkSamplerCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = filter,
      .minFilter = filter,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .unnormalizedCoordinates = VK_FALSE,
   };
   return vk_meta_create_sampler(&dev->vk, &dev->meta, &info, &key, sizeof(key),
                                 sampler_out);
}

static VkResult
hk_g17p_block_blit_image_pipeline(
   struct hk_device *dev, const struct hk_g17p_block_blit_image_key *key,
   VkSampler sampler, VkPipelineLayout *layout_out, VkPipeline *pipeline_out)
{
   const VkDescriptorSetLayoutBinding bindings[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .pImmutableSamplers = &sampler,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   };
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(struct hk_g17p_block_blit_image_push),
   };
   static const char layout_key_linear[] =
      "hk-g17p-block-blit-image-layout-linear";
   static const char layout_key_nearest[] =
      "hk-g17p-block-blit-image-layout-nearest";
   const char *layout_key =
      key->filter_linear ? layout_key_linear : layout_key_nearest;
   const size_t layout_key_size = key->filter_linear
                                     ? sizeof(layout_key_linear)
                                     : sizeof(layout_key_nearest);

   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, &set_info, &push_range, layout_key, layout_key_size,
      layout_out);
   if (unlikely(result != VK_SUCCESS))
      return result;

   VkPipeline cached = vk_meta_lookup_pipeline(&dev->meta, key, sizeof(*key));
   if (cached != VK_NULL_HANDLE) {
      *pipeline_out = cached;
      return VK_SUCCESS;
   }

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_g17p_block_blit_image_shader(key),
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_info,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *layout_out,
   };

   result = vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &info, key,
                                            sizeof(*key), pipeline_out);
   ralloc_free(nir_info.nir);
   return result;
}

static bool
hk_g17p_block_blit_image_supported(const struct hk_device *dev,
                                   const struct hk_image *src,
                                   const struct hk_image *dst,
                                   const VkBlitImageInfo2 *info)
{
   if (!agx_chip_native_agx3(dev->dev.chip) || info->regionCount == 0 ||
       info->regionCount > 256 ||
       (info->filter != VK_FILTER_NEAREST &&
        info->filter != VK_FILTER_LINEAR) ||
       src->vk.image_type != VK_IMAGE_TYPE_2D ||
       dst->vk.image_type != VK_IMAGE_TYPE_2D ||
       src->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       dst->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       src->plane_count != 1 || dst->plane_count != 1 ||
       src->planes[0].sparse_map || dst->planes[0].sparse_map ||
       (src->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) ||
       (dst->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) ||
       (dst->g17p_storage_decomp &&
        p_atomic_read(&dst->g17p_storage_demoted)) ||
       vk_format_is_depth_or_stencil(src->vk.format) ||
       vk_format_is_depth_or_stencil(dst->vk.format) ||
       vk_format_is_block_compressed(src->vk.format) ||
       vk_format_is_block_compressed(dst->vk.format) ||
       vk_format_is_int(src->vk.format) ||
       !hk_g17p_transfer_src_layout_supported(info->srcImageLayout) ||
       !hk_g17p_transfer_dst_layout_supported(info->dstImageLayout))
      return false;

   struct hk_g17p_block_xfer_format_desc dst_desc;
   if (!hk_g17p_block_xfer_format_info(dst->vk.format, &dst_desc) ||
       dst_desc.is_int)
      return false;

   const enum pipe_format src_pfmt = hk_format_to_pipe_format(src->vk.format);
   if (src_pfmt <= PIPE_FORMAT_NONE || src_pfmt >= PIPE_FORMAT_COUNT ||
       !ail_is_valid_pixel_format(src_pfmt) ||
       util_format_get_blockwidth(src_pfmt) != 1 ||
       util_format_get_blockheight(src_pfmt) != 1 ||
       hk_padded_image_format(src_pfmt) != src_pfmt ||
       hk_scaled_texture_format(src_pfmt) != PIPE_FORMAT_NONE ||
       hk_format_needs_opaque_black_emulation(src_pfmt))
      return false;

   const struct ail_layout *src_layout = &src->planes[0].layout;
   const struct ail_layout *dst_layout = &dst->planes[0].layout;
   if (dst_layout->tiling != AIL_TILING_GPU || !dst_layout->compressed ||
       dst_layout->policy == AIL_LAYOUT_POLICY_M5)
      return false;

   if (src_layout->tiling == AIL_TILING_LINEAR) {
      if (src_layout->compressed || src->vk.mip_levels != 1 ||
          src->vk.array_layers != 1)
         return false;
      const uint32_t stride_B = ail_get_linear_stride_B(src_layout, 0);
      if (stride_B < 16 || (stride_B & 0xfu) != 0 ||
          ((stride_B - 16u) >> 4) > 0xffffu)
         return false;
   } else if (src_layout->tiling != AIL_TILING_GPU) {
      return false;
   }

   if (!ail_is_view_compatible(src_layout, src_pfmt) ||
       !ail_is_view_compatible(
          dst_layout, hk_format_to_pipe_format(dst_desc.pbe_view_format)))
      return false;

   const uint64_t src_base = hk_image_base_address(src, 0);
   const uint64_t dst_base = hk_image_base_address(dst, 0);
   if (!src_base || !dst_base || (src_base & 0xfu) != 0 ||
       (src_layout->compressed &&
        ((src_base + src_layout->metadata_offset_B) & 0xfu) != 0) ||
       (dst_base & 0xfu) != 0 ||
       ((dst_base + dst_layout->metadata_offset_B) & 0xfu) != 0 ||
       __atomic_load_n(&src->has_va_alias, __ATOMIC_SEQ_CST) != 0 ||
       __atomic_load_n(&dst->has_va_alias, __ATOMIC_SEQ_CST) != 0)
      return false;
   if (src != dst && hk_g17p_va_ranges_overlap(src_base, src_layout->size_B,
                                               dst_base, dst_layout->size_B))
      return false;

   const uint32_t max_gx =
      dev->vk.physical->properties.maxComputeWorkGroupCount[0];
   const uint32_t max_gy =
      dev->vk.physical->properties.maxComputeWorkGroupCount[1];
   if (!max_gx || !max_gy)
      return false;

   struct hk_g17p_block_tile_rect dst_rects[256];
   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageBlit2 *region = &info->pRegions[r];
      if (region->srcSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          region->dstSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          region->srcSubresource.mipLevel >= src->vk.mip_levels ||
          region->dstSubresource.mipLevel >= dst->vk.mip_levels)
         return false;

      const uint32_t src_level = region->srcSubresource.mipLevel;
      const uint32_t dst_level = region->dstSubresource.mipLevel;
      if (!ail_is_level_logically_compressed(dst_layout, dst_level))
         return false;

      struct hk_blit_region_plan plan;
      if (!hk_g17p_block_blit_plan_region(
             region, u_minify(src_layout->width_px, src_level),
             u_minify(src_layout->height_px, src_level),
             u_minify(dst_layout->width_px, dst_level),
             u_minify(dst_layout->height_px, dst_level), &plan))
         return false;

      if (DIV_ROUND_UP(plan.width, HK_G17P_BLOCK_MIP_TILE) > max_gx ||
          DIV_ROUND_UP(plan.height, HK_G17P_BLOCK_MIP_TILE) > max_gy)
         return false;

      const uint32_t src_layers = vk_image_subresource_layer_count(
         &src->vk, &region->srcSubresource);
      const uint32_t dst_layers = vk_image_subresource_layer_count(
         &dst->vk, &region->dstSubresource);
      const uint32_t src_first = region->srcSubresource.baseArrayLayer;
      const uint32_t dst_first = region->dstSubresource.baseArrayLayer;
      if (!src_layers || src_layers != dst_layers ||
          src_first > src->vk.array_layers ||
          src_layers > src->vk.array_layers - src_first ||
          dst_first > dst->vk.array_layers ||
          dst_layers > dst->vk.array_layers - dst_first)
         return false;

      if ((src_first > 0 || src_layers > 1) &&
          (!src_layout->layer_stride_B ||
           (src_layout->layer_stride_B & 0xfu) != 0 ||
           (src_layout->compressed &&
            (!src_layout->compression_layer_stride_B ||
             (src_layout->compression_layer_stride_B & 0xfu) != 0))))
         return false;
      if ((dst_first > 0 || dst_layers > 1) &&
          (!dst_layout->layer_stride_B ||
           (dst_layout->layer_stride_B & 0xfu) != 0 ||
           !dst_layout->compression_layer_stride_B ||
           (dst_layout->compression_layer_stride_B & 0xfu) != 0))
         return false;

      if (src == dst && src_level == dst_level &&
          src_first < dst_first + dst_layers &&
          dst_first < src_first + src_layers)
         return false;

      dst_rects[r] = (struct hk_g17p_block_tile_rect){
         .level = dst_level,
         .base_layer = dst_first,
         .layer_count = dst_layers,
         .x0 = plan.dst_x0,
         .y0 = plan.dst_y0,
         .width = plan.width,
         .height = plan.height,
      };
      for (uint32_t p = 0; p < r; ++p) {
         if (hk_g17p_block_tile_rects_overlap(&dst_rects[r], &dst_rects[p]))
            return false;

         if (src == dst) {
            const VkImageBlit2 *pr = &info->pRegions[p];
            const uint32_t p_src_level = pr->srcSubresource.mipLevel;
            const uint32_t p_src_first = pr->srcSubresource.baseArrayLayer;
            const uint32_t p_src_layers = vk_image_subresource_layer_count(
               &src->vk, &pr->srcSubresource);
            const uint32_t p_dst_level = pr->dstSubresource.mipLevel;
            const uint32_t p_dst_first = pr->dstSubresource.baseArrayLayer;
            const uint32_t p_dst_layers = vk_image_subresource_layer_count(
               &dst->vk, &pr->dstSubresource);
            if ((p_dst_level == src_level &&
                 p_dst_first < src_first + src_layers &&
                 src_first < p_dst_first + p_dst_layers) ||
                (dst_level == p_src_level &&
                 dst_first < p_src_first + p_src_layers &&
                 p_src_first < dst_first + dst_layers))
               return false;
         }
      }
   }

   return true;
}

static void
hk_g17p_block_blit_image(struct hk_cmd_buffer *cmd, struct hk_image *src,
                         struct hk_image *dst, const VkBlitImageInfo2 *info)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkCommandBuffer handle = vk_command_buffer_to_handle(&cmd->vk);
   const struct ail_layout *src_layout = &src->planes[0].layout;
   const struct ail_layout *dst_layout = &dst->planes[0].layout;

   struct hk_g17p_block_xfer_format_desc dst_desc;
   ASSERTED const bool fmt_ok =
      hk_g17p_block_xfer_format_info(dst->vk.format, &dst_desc);
   assert(fmt_ok && !dst_desc.is_int);

   VkSampler sampler;
   VkResult result = hk_g17p_block_blit_sampler(dev, info->filter, &sampler);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   const uint64_t src_base = hk_image_base_address(src, 0);
   const uint64_t dst_base = hk_image_base_address(dst, 0);
   VkPipeline bound_pipeline = VK_NULL_HANDLE;
   VkPipelineLayout layout = VK_NULL_HANDLE;

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageBlit2 *region = &info->pRegions[r];
      const uint32_t src_level = region->srcSubresource.mipLevel;
      const uint32_t dst_level = region->dstSubresource.mipLevel;
      struct hk_blit_region_plan plan;
      ASSERTED const bool plan_ok = hk_g17p_block_blit_plan_region(
         region, u_minify(src_layout->width_px, src_level),
         u_minify(src_layout->height_px, src_level),
         u_minify(dst_layout->width_px, dst_level),
         u_minify(dst_layout->height_px, dst_level), &plan);
      assert(plan_ok);

      const struct hk_g17p_block_blit_image_key key = {
         .key_type = HK_META_OBJECT_KEY_G17P_BLOCK_BLIT_IMAGE,
         .fmt = (uint8_t)dst_desc.fmt,
         .exact_tile = (plan.width % HK_G17P_BLOCK_MIP_TILE) == 0 &&
                       (plan.height % HK_G17P_BLOCK_MIP_TILE) == 0,
         .filter_linear = info->filter == VK_FILTER_LINEAR ? 1u : 0u,
         .pad = 0,
      };
      VkPipeline pipeline;
      result = hk_g17p_block_blit_image_pipeline(dev, &key, sampler, &layout,
                                                 &pipeline);
      if (unlikely(result != VK_SUCCESS)) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return;
      }
      if (pipeline != bound_pipeline) {
         disp->CmdBindPipeline(handle, VK_PIPELINE_BIND_POINT_COMPUTE,
                               pipeline);
         bound_pipeline = pipeline;
      }

      const uint32_t layers = vk_image_subresource_layer_count(
         &src->vk, &region->srcSubresource);
      const uint32_t gx = DIV_ROUND_UP(plan.width, HK_G17P_BLOCK_MIP_TILE);
      const uint32_t gy = DIV_ROUND_UP(plan.height, HK_G17P_BLOCK_MIP_TILE);

      for (uint32_t l = 0; l < layers; ++l) {
         const uint32_t src_layer = region->srcSubresource.baseArrayLayer + l;
         const uint32_t dst_layer = region->dstSubresource.baseArrayLayer + l;

         VkImageView src_view, dst_view;
         const VkImageViewUsageCreateInfo src_view_usage = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
         };
         const VkImageViewCreateInfo src_view_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
            .pNext = &src_view_usage,
            .image = hk_image_to_handle(src),
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = src->vk.format,
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .baseMipLevel = src_level,
               .levelCount = 1,
               .baseArrayLayer = src_layer,
               .layerCount = 1,
            },
         };
         result = vk_meta_create_image_view(&cmd->vk, &dev->meta,
                                            &src_view_info, &src_view);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }

         const VkImageViewUsageCreateInfo dst_view_usage = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            .usage = VK_IMAGE_USAGE_STORAGE_BIT,
         };
         const VkImageViewCreateInfo dst_view_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
            .pNext = &dst_view_usage,
            .image = hk_image_to_handle(dst),
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = dst_desc.pbe_view_format,
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .baseMipLevel = dst_level,
               .levelCount = 1,
               .baseArrayLayer = dst_layer,
               .layerCount = 1,
            },
         };
         result = vk_meta_create_image_view(&cmd->vk, &dev->meta,
                                            &dst_view_info, &dst_view);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }

         const VkDescriptorImageInfo src_info = {
            .sampler = VK_NULL_HANDLE,
            .imageLayout = info->srcImageLayout,
            .imageView = src_view,
         };
         const VkDescriptorImageInfo dst_info = {
            .imageLayout = info->dstImageLayout,
            .imageView = dst_view,
         };
         const VkWriteDescriptorSet writes[2] = {
            {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstBinding = 0,
               .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
               .descriptorCount = 1,
               .pImageInfo = &src_info,
            },
            {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstBinding = 1,
               .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
               .descriptorCount = 1,
               .pImageInfo = &dst_info,
            },
         };
         disp->CmdPushDescriptorSetKHR(handle, VK_PIPELINE_BIND_POINT_COMPUTE,
                                       layout, 0, ARRAY_SIZE(writes), writes);
         if (vk_command_buffer_has_error(&cmd->vk))
            return;

         const struct hk_g17p_block_blit_image_push push = {
            .x_off = plan.x_off,
            .y_off = plan.y_off,
            .x_scale = plan.x_scale,
            .y_scale = plan.y_scale,
            .dst_x0 = plan.dst_x0,
            .dst_y0 = plan.dst_y0,
            .width = plan.width,
            .height = plan.height,
         };
         disp->CmdPushConstants(handle, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                sizeof(push), &push);

         hk_meta_reserve_compute_attachment_pair(cmd, src_base,
                                                 src_layout->size_B, dst_base,
                                                 dst_layout->size_B);
         disp->CmdDispatch(handle, gx, gy, 1);
         if (vk_command_buffer_has_error(&cmd->vk))
            return;
         hk_meta_record_compute_attachment_pair(cmd, src_base,
                                                src_layout->size_B, dst_base,
                                                dst_layout->size_B);
         if (dst->g17p_storage_decomp) {
            hk_g17p_storage_cmd_mark_dirty(cmd, dst, dst_level, 1, dst_layer,
                                           1);
         }
      }
   }
}

/*
 * AGX3 Gen10 compute blit: scaled, flipped, filtered or format-converting
 * vkCmdBlitImage2 into colour images.
 *
 * Gen10 (M5 and G18G) storage PBE stores convert to the destination format,
 * sRGB encoding included, write losslessly compressed tiles and keep their
 * metadata coherent, so a blit needs no render pass. A render pass for a small
 * destination (bloom and exposure chains, HDR mipmaps, thumbnails) costs more
 * in tiling, end-of-tile and compute/graphics synchronization than the blit
 * itself. Large destinations stay with the tile renderer, see
 * hk_gen10_compressed_transfer_use_tile_pass().
 *
 * As in hk_agx3_gen10_copy_compressed_image(), each 16x16 workgroup covers one
 * aligned 16x16 texel block in Morton order, so a 32-lane warp writes one 8x4
 * subtile and two workgroups never share a compression block.
 */
#define HK_AGX3_GEN10_BLIT_WG_SIZE 16

struct hk_agx3_gen10_blit_image_key {
   enum hk_meta_object_key_type key_type;
   uint32_t filter;
};
static_assert(sizeof(struct hk_agx3_gen10_blit_image_key) == 8,
              "AGX3 Gen10 blit key must have no implicit padding");

struct hk_agx3_gen10_blit_image_push {
   float x_off;
   float y_off;
   float x_scale;
   float y_scale;
   uint32_t tile_x0;
   uint32_t tile_y0;
   uint32_t dst_x0;
   uint32_t dst_y0;
   uint32_t width;
   uint32_t height;
};
static_assert(sizeof(struct hk_agx3_gen10_blit_image_push) == 40,
              "AGX3 Gen10 blit push data must be tightly packed");

#define gen10_blit_push(b, field)                                              \
   nir_load_push_constant(                                                     \
      b, 1,                                                                    \
      sizeof(((struct hk_agx3_gen10_blit_image_push *)0)->field) * 8,          \
      nir_imm_int(b, offsetof(struct hk_agx3_gen10_blit_image_push, field)))

static nir_shader *
build_agx3_gen10_blit_image_shader(void)
{
   nir_builder build = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "hk-agx3-gen10-blit-image");
   nir_builder *b = &build;
   b->shader->info.workgroup_size[0] = HK_AGX3_GEN10_BLIT_WG_SIZE;
   b->shader->info.workgroup_size[1] = HK_AGX3_GEN10_BLIT_WG_SIZE;
   b->shader->info.workgroup_size[2] = 1;

   nir_variable *src_tex = nir_variable_create(
      b->shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "source");
   src_tex->data.descriptor_set = 0;
   src_tex->data.binding = 0;

   /* The PBE descriptor holds the format, one shader serves all of them. */
   nir_variable *dst_img = nir_variable_create(
      b->shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT), "dest");
   dst_img->data.descriptor_set = 0;
   dst_img->data.binding = 1;
   dst_img->data.image.format = PIPE_FORMAT_NONE;
   dst_img->data.access = ACCESS_NON_READABLE;

   nir_def *lid = nir_load_local_invocation_id(b);
   nir_def *wg = nir_load_workgroup_id(b);
   nir_def *inv = nir_ior(b, nir_channel(b, lid, 0),
                          nir_ishl_imm(b, nir_channel(b, lid, 1), 4));
   nir_def *px =
      nir_iadd(b,
               nir_iadd(b, gen10_blit_push(b, tile_x0),
                        nir_ishl_imm(b, nir_channel(b, wg, 0), 4)),
               hk_nir_compact_bits_8(b, inv));
   nir_def *py =
      nir_iadd(b,
               nir_iadd(b, gen10_blit_push(b, tile_y0),
                        nir_ishl_imm(b, nir_channel(b, wg, 1), 4)),
               hk_nir_compact_bits_8(b, nir_ushr_imm(b, inv, 1)));

   nir_def *dx = nir_isub(b, px, gen10_blit_push(b, dst_x0));
   nir_def *dy = nir_isub(b, py, gen10_blit_push(b, dst_y0));
   nir_if *bounds_if = nir_push_if(
      b, nir_iand(b, nir_ult(b, dx, gen10_blit_push(b, width)),
                  nir_ult(b, dy, gen10_blit_push(b, height))));
   bounds_if->control = nir_selection_control_dont_flatten;
   {
      nir_def *zero = nir_imm_int(b, 0);
      nir_def *u = nir_ffma_weak(b, nir_fadd_imm(b, nir_u2f32(b, px), 0.5),
                                 gen10_blit_push(b, x_scale),
                                 gen10_blit_push(b, x_off));
      nir_def *v = nir_ffma_weak(b, nir_fadd_imm(b, nir_u2f32(b, py), 0.5),
                                 gen10_blit_push(b, y_scale),
                                 gen10_blit_push(b, y_off));

      nir_deref_instr *src = nir_build_deref_var(b, src_tex);
      nir_def *texel =
         nir_tex(b, nir_vec2(b, u, v), .lod = nir_imm_float(b, 0.0f),
                 .texture_deref = src, .sampler_deref = src);
      /* hk_agx3_gen10_blit_image_supported() rejects scaled formats, the
       * source view has one level and one layer, and binding 0 carries an
       * immutable CLAMP_TO_EDGE sampler with zero LOD bias. */
      nir_def_as_tex(texel)->backend_flags =
         AGX_TEXTURE_FLAG_NO_CLAMP | HK_TEXTURE_FLAG_NO_SCALED;

      nir_image_deref_store(
         b, &nir_build_deref_var(b, dst_img)->def,
         nir_vec4(b, px, py, zero, zero), zero, texel, zero,
         .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = false,
         .format = PIPE_FORMAT_NONE, .src_type = nir_type_float32);
   }
   nir_pop_if(b, bounds_if);

   return b->shader;
}

#undef gen10_blit_push

static VkResult
hk_agx3_gen10_blit_image_pipeline(struct hk_device *dev, VkFilter filter,
                                  VkPipelineLayout *layout_out,
                                  VkPipeline *pipeline_out)
{
   VkSampler sampler;
   VkResult result = hk_g17p_block_blit_sampler(dev, filter, &sampler);
   if (unlikely(result != VK_SUCCESS))
      return result;

   const VkDescriptorSetLayoutBinding bindings[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .pImmutableSamplers = &sampler,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   };
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(struct hk_agx3_gen10_blit_image_push),
   };
   static const char layout_key_linear[] =
      "hk-agx3-gen10-blit-image-layout-linear";
   static const char layout_key_nearest[] =
      "hk-agx3-gen10-blit-image-layout-nearest";
   const bool linear = filter == VK_FILTER_LINEAR;

   result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, &set_info, &push_range,
      linear ? layout_key_linear : layout_key_nearest,
      linear ? sizeof(layout_key_linear) : sizeof(layout_key_nearest),
      layout_out);
   if (unlikely(result != VK_SUCCESS))
      return result;

   /* The immutable sampler is part of the layout, so each filter has its own
    * pipeline. */
   const struct hk_agx3_gen10_blit_image_key key = {
      .key_type = HK_META_OBJECT_KEY_AGX3_GEN10_BLIT_IMAGE,
      .filter = (uint32_t)filter,
   };
   VkPipeline cached = vk_meta_lookup_pipeline(&dev->meta, &key, sizeof(key));
   if (cached != VK_NULL_HANDLE) {
      *pipeline_out = cached;
      return VK_SUCCESS;
   }

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_agx3_gen10_blit_image_shader(),
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_info,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *layout_out,
   };

   result = vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &info, &key,
                                            sizeof(key), pipeline_out);
   ralloc_free(nir_info.nir);
   return result;
}

static bool
hk_agx3_gen10_blit_image_supported(const struct hk_cmd_buffer *cmd,
                                   const struct hk_image *src,
                                   const struct hk_image *dst,
                                   const VkBlitImageInfo2 *info)
{
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!hk_agx3_compressed_buf2img_chip_supported(dev->dev.chip) ||
       !hk_chip_supports_compressed_storage_pbe(dev->dev.chip) ||
       info->regionCount == 0 ||
       (info->filter != VK_FILTER_NEAREST &&
        info->filter != VK_FILTER_LINEAR) ||
       src->vk.image_type != VK_IMAGE_TYPE_2D ||
       dst->vk.image_type != VK_IMAGE_TYPE_2D ||
       src->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       dst->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       src->plane_count != 1 || dst->plane_count != 1 ||
       src->planes[0].sparse_map || dst->planes[0].sparse_map ||
       (src->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) ||
       (dst->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) ||
       !hk_agx3_gen10_blit_dst_format_supported(dst->vk.format) ||
       vk_format_is_depth_or_stencil(src->vk.format) ||
       vk_format_is_block_compressed(src->vk.format) ||
       vk_format_is_int(src->vk.format) ||
       !hk_g17p_transfer_src_layout_supported(info->srcImageLayout) ||
       !hk_g17p_transfer_dst_layout_supported(info->dstImageLayout))
      return false;

   /* The source is sampled through its own format. Formats whose sampling
    * needs help from the shader keep the graphics path. */
   const enum pipe_format src_pfmt = hk_format_to_pipe_format(src->vk.format);
   if (src_pfmt <= PIPE_FORMAT_NONE || src_pfmt >= PIPE_FORMAT_COUNT ||
       !ail_is_valid_pixel_format(src_pfmt) ||
       util_format_get_blockwidth(src_pfmt) != 1 ||
       util_format_get_blockheight(src_pfmt) != 1 ||
       hk_padded_image_format(src_pfmt) != src_pfmt ||
       hk_scaled_texture_format(src_pfmt) != PIPE_FORMAT_NONE ||
       hk_format_needs_opaque_black_emulation(src_pfmt))
      return false;

   const struct ail_layout *src_layout = &src->planes[0].layout;
   const struct ail_layout *dst_layout = &dst->planes[0].layout;
   if (dst_layout->tiling != AIL_TILING_GPU)
      return false;

   if (src_layout->tiling == AIL_TILING_LINEAR) {
      if (src_layout->compressed || src->vk.mip_levels != 1 ||
          src->vk.array_layers != 1)
         return false;
      const uint32_t stride_B = ail_get_linear_stride_B(src_layout, 0);
      if (stride_B < 16 || (stride_B & 0xfu) != 0 ||
          ((stride_B - 16u) >> 4) > 0xffffu)
         return false;
   } else if (src_layout->tiling != AIL_TILING_GPU) {
      return false;
   }

   if (!ail_is_view_compatible(src_layout, src_pfmt) ||
       !ail_is_view_compatible(dst_layout,
                               hk_format_to_pipe_format(dst->vk.format)))
      return false;

   const uint64_t src_base = hk_image_base_address(src, 0);
   const uint64_t dst_base = hk_image_base_address(dst, 0);
   if (!src_base || !dst_base || (src_base & 0xfu) != 0 ||
       (src_layout->compressed &&
        ((src_base + src_layout->metadata_offset_B) & 0xfu) != 0) ||
       (dst_base & 0x3fu) != 0 ||
       (dst_layout->compressed &&
        ((dst_base + dst_layout->metadata_offset_B) & 0xfu) != 0))
      return false;
   if (src != dst &&
       (__atomic_load_n(&src->has_va_alias, __ATOMIC_SEQ_CST) != 0 ||
        __atomic_load_n(&dst->has_va_alias, __ATOMIC_SEQ_CST) != 0 ||
        hk_g17p_va_ranges_overlap(src_base, src_layout->size_B, dst_base,
                                  dst_layout->size_B)))
      return false;

   const uint32_t max_gx =
      dev->vk.physical->properties.maxComputeWorkGroupCount[0];
   const uint32_t max_gy =
      dev->vk.physical->properties.maxComputeWorkGroupCount[1];
   const bool queue_has_graphics = hk_cmd_queue_has_graphics(cmd);
   const uint64_t max_gen10_pixels = hk_fs2cs_max_pixels(dev->dev.chip);

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageBlit2 *region = &info->pRegions[r];
      const uint32_t src_level = region->srcSubresource.mipLevel;
      const uint32_t dst_level = region->dstSubresource.mipLevel;
      if (region->srcSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          region->dstSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          src_level >= src->vk.mip_levels || dst_level >= dst->vk.mip_levels)
         return false;

      struct hk_blit_region_plan plan;
      struct hk_agx3_gen10_copy_grid grid;
      if (!hk_blit_plan_region(region,
                               u_minify(src_layout->width_px, src_level),
                               u_minify(src_layout->height_px, src_level),
                               u_minify(dst_layout->width_px, dst_level),
                               u_minify(dst_layout->height_px, dst_level),
                               &plan) ||
          !hk_agx3_gen10_copy_grid_init(plan.dst_x0, plan.dst_y0, plan.width,
                                        plan.height, max_gx, max_gy, &grid))
         return false;

      const uint32_t src_first = region->srcSubresource.baseArrayLayer;
      const uint32_t dst_first = region->dstSubresource.baseArrayLayer;
      const uint32_t layers =
         vk_image_subresource_layer_count(&src->vk, &region->srcSubresource);
      if (!layers ||
          layers != vk_image_subresource_layer_count(
                       &dst->vk, &region->dstSubresource) ||
          src_first > src->vk.array_layers ||
          layers > src->vk.array_layers - src_first ||
          dst_first > dst->vk.array_layers ||
          layers > dst->vk.array_layers - dst_first)
         return false;

      if ((src_first > 0 || layers > 1) &&
          (!src_layout->layer_stride_B ||
           (src_layout->layer_stride_B & 0xfu) != 0 ||
           (src_layout->compressed &&
            (!src_layout->compression_layer_stride_B ||
             (src_layout->compression_layer_stride_B & 0xfu) != 0))))
         return false;
      if ((dst_first > 0 || layers > 1) &&
          (!dst_layout->layer_stride_B ||
           (dst_layout->layer_stride_B & 0x3fu) != 0 ||
           (dst_layout->compressed &&
            (!dst_layout->compression_layer_stride_B ||
             (dst_layout->compression_layer_stride_B & 0xfu) != 0))))
         return false;

      const uint64_t slice_px = (uint64_t)plan.width * plan.height;
      const uint64_t pass_px =
         slice_px > UINT64_MAX / layers ? UINT64_MAX : slice_px * layers;
      if (hk_gen10_compressed_transfer_use_tile_pass(pass_px, max_gen10_pixels,
                                                     queue_has_graphics))
         return false;

      /* No region of an in-place blit may read what another one writes. */
      if (src == dst) {
         for (uint32_t s = 0; s < info->regionCount; ++s) {
            const VkImageBlit2 *sr = &info->pRegions[s];
            const uint32_t sr_first = sr->srcSubresource.baseArrayLayer;
            const uint32_t sr_layers = vk_image_subresource_layer_count(
               &src->vk, &sr->srcSubresource);
            if (sr->srcSubresource.mipLevel == dst_level &&
                sr_first < dst_first + layers &&
                dst_first < sr_first + sr_layers)
               return false;
         }
      }
   }

   return true;
}

static void
hk_agx3_gen10_blit_image(struct hk_cmd_buffer *cmd, struct hk_image *src,
                         struct hk_image *dst, const VkBlitImageInfo2 *info)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   const struct vk_physical_device *pdev = dev->vk.physical;
   VkCommandBuffer handle = vk_command_buffer_to_handle(&cmd->vk);
   const struct ail_layout *src_layout = &src->planes[0].layout;
   const struct ail_layout *dst_layout = &dst->planes[0].layout;
   const uint64_t src_base = hk_image_base_address(src, 0);
   const uint64_t dst_base = hk_image_base_address(dst, 0);

   VkPipelineLayout layout;
   VkPipeline pipeline;
   VkResult result =
      hk_agx3_gen10_blit_image_pipeline(dev, info->filter, &layout, &pipeline);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }
   disp->CmdBindPipeline(handle, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

   struct hk_agx3_gen10_copy_rect batch_rects[64];
   uint32_t batch_count = 0;

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageBlit2 *region = &info->pRegions[r];
      const uint32_t src_level = region->srcSubresource.mipLevel;
      const uint32_t dst_level = region->dstSubresource.mipLevel;
      const uint32_t layers =
         vk_image_subresource_layer_count(&src->vk, &region->srcSubresource);

      struct hk_blit_region_plan plan;
      ASSERTED const bool planned =
         hk_blit_plan_region(region, u_minify(src_layout->width_px, src_level),
                             u_minify(src_layout->height_px, src_level),
                             u_minify(dst_layout->width_px, dst_level),
                             u_minify(dst_layout->height_px, dst_level), &plan);
      struct hk_agx3_gen10_copy_grid grid;
      ASSERTED const bool gridded = hk_agx3_gen10_copy_grid_init(
         plan.dst_x0, plan.dst_y0, plan.width, plan.height,
         pdev->properties.maxComputeWorkGroupCount[0],
         pdev->properties.maxComputeWorkGroupCount[1], &grid);
      assert(planned && gridded);

      for (uint32_t l = 0; l < layers; ++l) {
         const uint32_t src_layer = region->srcSubresource.baseArrayLayer + l;
         const uint32_t dst_layer = region->dstSubresource.baseArrayLayer + l;

         /* Regions that share a 16x16 block of one subresource would merge
          * into the same compressed block at the same time. */
         const struct hk_agx3_gen10_copy_rect rect = {
            .level = dst_level,
            .layer = dst_layer,
            .tile_x0 = grid.tile_x0,
            .tile_y0 = grid.tile_y0,
            .groups_x = grid.groups_x,
            .groups_y = grid.groups_y,
         };
         if (hk_agx3_gen10_copy_needs_barrier(
                batch_rects, batch_count, ARRAY_SIZE(batch_rects), &rect)) {
            const VkMemoryBarrier2 barrier = {
               .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
               .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
               .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
               .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
               .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            };
            const VkDependencyInfo dep = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .memoryBarrierCount = 1,
               .pMemoryBarriers = &barrier,
            };
            disp->CmdPipelineBarrier2(handle, &dep);
            batch_count = 0;
         }
         batch_rects[batch_count++] = rect;

         VkImageView src_view, dst_view;
         const VkImageViewUsageCreateInfo src_view_usage = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
         };
         const VkImageViewCreateInfo src_view_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
            .pNext = &src_view_usage,
            .image = hk_image_to_handle(src),
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = src->vk.format,
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .baseMipLevel = src_level,
               .levelCount = 1,
               .baseArrayLayer = src_layer,
               .layerCount = 1,
            },
         };
         const VkImageViewUsageCreateInfo dst_view_usage = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            .usage = VK_IMAGE_USAGE_STORAGE_BIT,
         };
         const VkImageViewCreateInfo dst_view_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
            .pNext = &dst_view_usage,
            .image = hk_image_to_handle(dst),
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = dst->vk.format,
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .baseMipLevel = dst_level,
               .levelCount = 1,
               .baseArrayLayer = dst_layer,
               .layerCount = 1,
            },
         };
         result = vk_meta_create_image_view(&cmd->vk, &dev->meta,
                                            &src_view_info, &src_view);
         if (likely(result == VK_SUCCESS))
            result = vk_meta_create_image_view(&cmd->vk, &dev->meta,
                                               &dst_view_info, &dst_view);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }

         const VkDescriptorImageInfo src_info = {
            .imageLayout = info->srcImageLayout,
            .imageView = src_view,
         };
         const VkDescriptorImageInfo dst_info = {
            .imageLayout = info->dstImageLayout,
            .imageView = dst_view,
         };
         const VkWriteDescriptorSet writes[2] = {
            {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstBinding = 0,
               .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
               .descriptorCount = 1,
               .pImageInfo = &src_info,
            },
            {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstBinding = 1,
               .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
               .descriptorCount = 1,
               .pImageInfo = &dst_info,
            },
         };
         disp->CmdPushDescriptorSetKHR(handle, VK_PIPELINE_BIND_POINT_COMPUTE,
                                       layout, 0, ARRAY_SIZE(writes), writes);

         const struct hk_agx3_gen10_blit_image_push push = {
            .x_off = plan.x_off,
            .y_off = plan.y_off,
            .x_scale = plan.x_scale,
            .y_scale = plan.y_scale,
            .tile_x0 = grid.tile_x0,
            .tile_y0 = grid.tile_y0,
            .dst_x0 = plan.dst_x0,
            .dst_y0 = plan.dst_y0,
            .width = plan.width,
            .height = plan.height,
         };
         disp->CmdPushConstants(handle, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                sizeof(push), &push);

         hk_meta_reserve_compute_attachment_pair(cmd, src_base,
                                                 src_layout->size_B, dst_base,
                                                 dst_layout->size_B);
         disp->CmdDispatch(handle, grid.groups_x, grid.groups_y, 1);
         hk_meta_record_compute_attachment_pair(cmd, src_base,
                                                src_layout->size_B, dst_base,
                                                dst_layout->size_B);
         if (vk_command_buffer_has_error(&cmd->vk))
            return;
      }
   }
}

static void
hk_xfer_blitimage2(VkCommandBuffer commandBuffer,
                 const VkBlitImageInfo2 *pBlitImageInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_image, src_image, pBlitImageInfo->srcImage);
   VK_FROM_HANDLE(hk_image, dst_image, pBlitImageInfo->dstImage);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   perf_debug(cmd, "Blit image");

   if (hk_1to1_rgba8_blit_supported(cmd, src_image, dst_image,
                                    pBlitImageInfo)) {
      struct hk_meta_save save;
      hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      hk_1to1_rgba8_blit(cmd, src_image, dst_image, pBlitImageInfo);
      hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      return;
   }

   if (hk_g17p_compute_blit_supported(dev, src_image, dst_image,
                                      pBlitImageInfo)) {
      struct hk_meta_save save;
      hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      hk_g17p_compute_blit(cmd, src_image, dst_image, pBlitImageInfo);
      hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      return;
   }

   if (hk_compressed_mip_blit_supported(dev, src_image, dst_image,
                                         pBlitImageInfo)) {
      struct hk_meta_save save;
      hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      hk_compressed_mip_blit(cmd, src_image, dst_image, pBlitImageInfo);
      hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      return;
   }

   if (hk_agx3_gen10_mip_blit_supported(dev, src_image, dst_image,
                                        pBlitImageInfo)) {
      struct hk_meta_save save;
      hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      hk_agx3_gen10_mip_blit(cmd, src_image, dst_image, pBlitImageInfo);
      hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      return;
   }

   if (hk_agx3_gen10_blit_image_supported(cmd, src_image, dst_image,
                                          pBlitImageInfo)) {
      struct hk_meta_save save;
      hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      hk_agx3_gen10_blit_image(cmd, src_image, dst_image, pBlitImageInfo);
      hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      return;
   }

   if (hk_g17p_block_blit_image_supported(dev, src_image, dst_image,
                                          pBlitImageInfo)) {
      struct hk_meta_save save;
      hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      hk_g17p_block_blit_image(cmd, src_image, dst_image, pBlitImageInfo);
      hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      return;
   }

   if (agx_compute_only(&dev->dev)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
   if (agx_chip_native_agx3(dev->dev.chip) &&
       src_image->vk.image_type == VK_IMAGE_TYPE_2D &&
       dst_image->vk.image_type == VK_IMAGE_TYPE_2D) {
      for (uint32_t r = 0; r < pBlitImageInfo->regionCount; ++r) {
         const VkImageBlit2 *region = &pBlitImageInfo->pRegions[r];
         const uint32_t src_layers = vk_image_subresource_layer_count(
            &src_image->vk, &region->srcSubresource);
         const uint32_t dst_layers = vk_image_subresource_layer_count(
            &dst_image->vk, &region->dstSubresource);

         for (uint32_t layer = 0; layer < src_layers; ++layer) {
            VkImageBlit2 one;
            if (!hk_g17p_image_blit_slice(
                   dev->dev.chip, src_image->vk.image_type,
                   dst_image->vk.image_type, src_layers, dst_layers,
                   region, layer, &one)) {
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_FEATURE_NOT_PRESENT);
               break;
            }

            VkBlitImageInfo2 info = *pBlitImageInfo;
            info.regionCount = 1;
            info.pRegions = &one;
            /* Native optimal RGB images have four-component physical
             * storage.  Render the blit through that physical destination
             * view while preserving the logical source sampling format. */
            enum pipe_format logical =
               hk_format_to_pipe_format(dst_image->vk.format);
            enum pipe_format physical = hk_padded_image_format(logical);
            enum pipe_format scaled = hk_scaled_texture_format(physical);
            /* Scaled blits keep a floating-point shader interface. The
             * rendering and PBE paths select their integer physical storage
             * independently, avoiding an integer sampler type for a scaled
             * source (and preserving normalized USCALED filtering). */
            VkFormat dst_format = scaled != PIPE_FORMAT_NONE
                                     ? dst_image->vk.format
                                     : physical == logical
                                          ? dst_image->vk.format
                                          : vk_format_from_pipe_format(physical);
            vk_meta_blit_image(&cmd->vk, &dev->meta, &src_image->vk,
                               src_image->vk.format, info.srcImageLayout,
                               &dst_image->vk, dst_format, info.dstImageLayout,
                               1, &one, info.filter);
            if (vk_command_buffer_has_error(&cmd->vk))
               break;
         }

         if (vk_command_buffer_has_error(&cmd->vk))
            break;
      }
   } else {
      vk_meta_blit_image2(&cmd->vk, &dev->meta, pBlitImageInfo);
   }
   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
}

static void
hk_xfer_resolveimage2(VkCommandBuffer commandBuffer,
                    const VkResolveImageInfo2 *pResolveImageInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_image, src_image, pResolveImageInfo->srcImage);
   VK_FROM_HANDLE(hk_image, dst_image, pResolveImageInfo->dstImage);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   perf_debug(cmd, "Resolve");

   const struct ail_layout *src_layout = &src_image->planes[0].layout;
   const struct ail_layout *dst_layout = &dst_image->planes[0].layout;
   bool raw_unorm8x4 =
      src_image->vk.image_type == VK_IMAGE_TYPE_2D &&
      dst_image->vk.image_type == VK_IMAGE_TYPE_2D &&
      !(src_image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) &&
      !(dst_image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) &&
      src_image->vk.format == dst_image->vk.format &&
      hk_raw_resolve_unorm8x4_format_supported(src_image->vk.format) &&
      (src_image->vk.samples == VK_SAMPLE_COUNT_2_BIT ||
       src_image->vk.samples == VK_SAMPLE_COUNT_4_BIT) &&
      dst_image->vk.samples == VK_SAMPLE_COUNT_1_BIT &&
      src_image->plane_count == 1 && dst_image->plane_count == 1 &&
      src_layout->tiling == AIL_TILING_GPU &&
      (dst_layout->tiling == AIL_TILING_GPU ||
       dst_layout->tiling == AIL_TILING_LINEAR) &&
      !src_layout->compressed && !dst_layout->compressed &&
      pResolveImageInfo->regionCount != 0 &&
      hk_g17p_transfer_src_layout_supported(pResolveImageInfo->srcImageLayout) &&
      hk_g17p_transfer_dst_layout_supported(pResolveImageInfo->dstImageLayout);
   uint32_t raw_resolve_mode = 0;
   if (raw_unorm8x4) {
      const VkResolveImageModeInfoKHR *mode_info =
         vk_find_struct_const(pResolveImageInfo->pNext,
                              RESOLVE_IMAGE_MODE_INFO_KHR);
      if (mode_info != NULL) {
         if (mode_info->flags != 0) {
            raw_unorm8x4 = false;
         } else {
            switch (mode_info->resolveMode) {
            case VK_RESOLVE_MODE_AVERAGE_BIT:
               raw_resolve_mode = 0;
               break;
            case VK_RESOLVE_MODE_MIN_BIT:
               raw_resolve_mode = 1;
               break;
            case VK_RESOLVE_MODE_MAX_BIT:
               raw_resolve_mode = 2;
               break;
            default:
               raw_unorm8x4 = false;
               break;
            }
         }
      }
   }

   for (uint32_t r = 0; raw_unorm8x4 &&
                        r < pResolveImageInfo->regionCount; ++r) {
      const VkImageResolve2 *region = &pResolveImageInfo->pRegions[r];
      if (region->srcSubresource.mipLevel >= src_image->vk.mip_levels ||
          region->dstSubresource.mipLevel >= dst_image->vk.mip_levels) {
         raw_unorm8x4 = false;
         break;
      }
      const uint32_t src_layers = vk_image_subresource_layer_count(
         &src_image->vk, &region->srcSubresource);
      const uint32_t dst_layers = vk_image_subresource_layer_count(
         &dst_image->vk, &region->dstSubresource);
      const VkExtent3D src_extent = vk_image_mip_level_extent(
         &src_image->vk, region->srcSubresource.mipLevel);
      const VkExtent3D dst_extent = vk_image_mip_level_extent(
         &dst_image->vk, region->dstSubresource.mipLevel);
      raw_unorm8x4 =
         region->srcSubresource.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT &&
         region->dstSubresource.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT &&
         src_layers != 0 && src_layers == dst_layers &&
         region->extent.width != 0 && region->extent.height != 0 &&
         region->extent.depth == 1 && region->srcOffset.x >= 0 &&
         region->srcOffset.y >= 0 && region->srcOffset.z == 0 &&
         region->dstOffset.x >= 0 && region->dstOffset.y >= 0 &&
         region->dstOffset.z == 0 &&
         (uint32_t)region->srcOffset.x <= src_extent.width &&
         region->extent.width <=
            src_extent.width - (uint32_t)region->srcOffset.x &&
         (uint32_t)region->srcOffset.y <= src_extent.height &&
         region->extent.height <=
            src_extent.height - (uint32_t)region->srcOffset.y &&
         (uint32_t)region->dstOffset.x <= dst_extent.width &&
         region->extent.width <=
            dst_extent.width - (uint32_t)region->dstOffset.x &&
         (uint32_t)region->dstOffset.y <= dst_extent.height &&
         region->extent.height <=
            dst_extent.height - (uint32_t)region->dstOffset.y &&
         ail_get_level_size_B(src_layout, region->srcSubresource.mipLevel) <=
            UINT32_MAX &&
         ail_get_level_size_B(dst_layout, region->dstSubresource.mipLevel) <=
            UINT32_MAX &&
         (uint64_t)region->extent.width * region->extent.height <= UINT32_MAX;
   }

   if (raw_unorm8x4) {
      struct hk_meta_save save;
      hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      const enum agx_barrier barrier = hk_meta_overlap_barrier(dev);
      const uint64_t src_base = hk_image_base_address(src_image, 0);
      const uint64_t dst_base = hk_image_base_address(dst_image, 0);
      const bool was_global_store = cmd->state.xfer_global_store_recording;
      cmd->state.xfer_global_store_recording = true;
      for (uint32_t r = 0; r < pResolveImageInfo->regionCount; ++r) {
         const VkImageResolve2 *region = &pResolveImageInfo->pRegions[r];
         const uint32_t src_level = region->srcSubresource.mipLevel;
         const uint32_t dst_level = region->dstSubresource.mipLevel;
         const uint32_t layers = vk_image_subresource_layer_count(
            &src_image->vk, &region->srcSubresource);
         const struct ail_tile src_tile = src_layout->tilesize_el[src_level];
         const struct ail_tile dst_tile = dst_layout->tilesize_el[dst_level];
         const bool dst_tiled = dst_layout->tiling == AIL_TILING_GPU;
         const uint64_t src_level_size_B =
            hk_meta_level_size_B(src_layout, src_level);
         const uint64_t dst_level_size_B =
            hk_meta_level_size_B(dst_layout, dst_level);

         for (uint32_t layer = 0; layer < layers; ++layer) {
            const struct libagx_resolve_unorm8x4_args args = {
               .dest = dst_base +
                       ail_get_layer_level_B(
                          dst_layout,
                          region->dstSubresource.baseArrayLayer + layer,
                          dst_level),
               .src = src_base +
                      ail_get_layer_level_B(
                         src_layout,
                         region->srcSubresource.baseArrayLayer + layer,
                         src_level),
               .width_px = region->extent.width,
               .height_px = region->extent.height,
               .dest_x_px = region->dstOffset.x,
               .dest_y_px = region->dstOffset.y,
               .src_x_px = region->srcOffset.x,
               .src_y_px = region->srcOffset.y,
               .dest_pitch_B = dst_tiled
                                  ? 0
                                  : ail_get_linear_stride_B(dst_layout,
                                                            dst_level),
               .dest_stride_el = dst_layout->stride_el[dst_level],
               .src_stride_el = src_layout->stride_el[src_level],
               .dest_tile_width_el = dst_tile.width_el,
               .dest_tile_height_el = dst_tile.height_el,
               .src_tile_width_el = src_tile.width_el,
               .src_tile_height_el = src_tile.height_el,
               .sample_count = src_image->vk.samples,
               .dest_tiled = dst_tiled,
               .src_tiled = true,
               .resolve_mode = raw_resolve_mode,
            };
            const bool track_overlap =
               barrier == AGX_BARRIER_OVERLAP &&
               src_level_size_B <= UINT64_MAX - args.src &&
               dst_level_size_B <= UINT64_MAX - args.dest;
            const enum agx_barrier launch_barrier =
               track_overlap ? barrier : AGX_BARRIER_ALL;
            bool was_overlap = false;
            if (track_overlap) {
               was_overlap = hk_xfer_overlap_begin(
                  cmd, &(struct hk_xfer_range){args.src,
                                               args.src + src_level_size_B,
                                               args.dest,
                                               args.dest + dst_level_size_B});
            }
            libagx_resolve_unorm8x4_struct(
               cmd, agx_1d((uint64_t)region->extent.width *
                           region->extent.height),
               launch_barrier, args);
            if (track_overlap)
               hk_xfer_overlap_end(cmd, was_overlap);
            if (vk_command_buffer_has_error(&cmd->vk))
               break;
         }
         if (vk_command_buffer_has_error(&cmd->vk))
            break;
      }
      cmd->state.xfer_global_store_recording = was_global_store;
      hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      return;
   }

   if (hk_g17p_block_resolve_image_supported(dev, src_image, dst_image,
                                             pResolveImageInfo)) {
      struct hk_meta_save save;
      hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      hk_g17p_block_resolve_image(cmd, src_image, dst_image,
                                  pResolveImageInfo);
      hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      return;
   }

   if (agx_compute_only(&dev->dev)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
   /* HAL200 writes a compressed colour array one layer at a time: the
    * qualified BG/EOT contract is single-layer, so a layered render through
    * the generic resolve path reaches a compressed source array's
    * per-layer metadata through hardware stride derivation that is not
    * reliable at --jobs 4 concurrency. hk_CmdCopyImage and
    * hk_CmdBlitImage split 2D-array regions into per-slice passes on the
    * same contract; apply the same split here so the generic resolve runs
    * one layer at a time whenever either image is a compressed 2D
    * array. */
   if (agx_chip_native_agx3(dev->dev.chip) &&
       src_image->vk.image_type == VK_IMAGE_TYPE_2D &&
       dst_image->vk.image_type == VK_IMAGE_TYPE_2D &&
       (src_layout->compressed || dst_layout->compressed)) {
      for (uint32_t r = 0; r < pResolveImageInfo->regionCount; ++r) {
         const VkImageResolve2 *region = &pResolveImageInfo->pRegions[r];
         const uint32_t src_slices =
            vk_image_subresource_layer_count(&src_image->vk,
                                             &region->srcSubresource);
         const uint32_t dst_slices =
            vk_image_subresource_layer_count(&dst_image->vk,
                                             &region->dstSubresource);

         for (uint32_t slice = 0; slice < src_slices; ++slice) {
            VkImageResolve2 one;
            if (!hk_g17p_image_resolve_slice(
                   dev->dev.chip, src_image->vk.image_type,
                   dst_image->vk.image_type, src_slices, dst_slices,
                   region, slice, &one)) {
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_FEATURE_NOT_PRESENT);
               break;
            }

            VkResolveImageInfo2 info = *pResolveImageInfo;
            info.regionCount = 1;
            info.pRegions = &one;
            vk_meta_resolve_image2(&cmd->vk, &dev->meta, &info);
            if (vk_command_buffer_has_error(&cmd->vk))
               break;
         }

         if (vk_command_buffer_has_error(&cmd->vk))
            break;
      }
   } else {
      vk_meta_resolve_image2(&cmd->vk, &dev->meta, pResolveImageInfo);
   }
   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
}

void
hk_meta_resolve_rendering(struct hk_cmd_buffer *cmd,
                          const VkRenderingInfo *pRenderingInfo)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);

   /* On AGX2, zs_emit with z = NaN discards the fragment even under
    * AGX_ZS_FUNC_ALWAYS (the depth-NEVER side-effect workaround relies on
    * this). When a combined D32_SFLOAT_S8_UINT pass resolves both depth and
    * stencil in one draw, a NaN depth sample -- including an uninitialized
    * compressed D32_SFLOAT tile -- kills the fragment and drops the stencil
    * resolve. Split combined depth/stencil resolves on AGX2 so the stencil
    * resolve runs without a depth export.
    */
   if (agx_chip_is_agx2(dev->dev.chip) &&
       pRenderingInfo->pDepthAttachment &&
       pRenderingInfo->pDepthAttachment->resolveMode != VK_RESOLVE_MODE_NONE &&
       pRenderingInfo->pStencilAttachment &&
       pRenderingInfo->pStencilAttachment->resolveMode != VK_RESOLVE_MODE_NONE) {
      VkRenderingInfo depth_info = *pRenderingInfo;
      depth_info.pStencilAttachment = NULL;
      vk_meta_resolve_rendering(&cmd->vk, &dev->meta, &depth_info);

      VkRenderingInfo stencil_info = *pRenderingInfo;
      stencil_info.colorAttachmentCount = 0;
      stencil_info.pColorAttachments = NULL;
      stencil_info.pDepthAttachment = NULL;
      vk_meta_resolve_rendering(&cmd->vk, &dev->meta, &stencil_info);
   } else {
      vk_meta_resolve_rendering(&cmd->vk, &dev->meta, pRenderingInfo);
   }

   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
}

static void
hk_cmd_copy(struct hk_cmd_buffer *cmd, uint64_t dst, uint64_t src, size_t size)
{
   if (!size)
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const enum agx_barrier barrier = hk_meta_overlap_barrier(dev);
   const bool track_overlap =
      barrier == AGX_BARRIER_OVERLAP &&
      size <= UINT64_MAX - src && size <= UINT64_MAX - dst;
   const enum agx_barrier launch_barrier =
      track_overlap ? barrier : AGX_BARRIER_ALL;
   const bool was_global_store = cmd->state.xfer_global_store_recording;
   bool was_overlap = false;

   if (track_overlap) {
      was_overlap = hk_xfer_overlap_begin(
         cmd, &(struct hk_xfer_range){src, src + size, dst, dst + size});
   }
   cmd->state.xfer_global_store_recording = true;

   /* Use vectorized copies for as much of the buffer as possible. This requires
    * that dst, src, and size are all properly aligned. Failing to check for
    * alignment on the buffers causes subtle and hard-to-debug issues!
    */
   bool ran_uint4 = false;
   if (size >= 16 && (dst & 0xf) == 0 && (src & 0xf) == 0) {
      unsigned uint4s = size / 16;
      unsigned bytes = uint4s * 16;

      libagx_copy_uint4(cmd, agx_1d(agx_copy_uint4_threads_x(uint4s)),
                        launch_barrier, dst, src, uint4s);

      dst += bytes;
      src += bytes;
      size -= bytes;
      ran_uint4 = true;
   }

   /* Use 32-bit copies when 16-byte alignment was unavailable, or when the
    * remaining tail is a clean 4-byte multiple (avoiding an extra dispatch
    * before a trailing byte copy). */
   if (size >= 4 && (dst & 0x3) == 0 && (src & 0x3) == 0 &&
       (!ran_uint4 || (size & 0x3) == 0)) {
      size_t uints = size / 4;
      if (uints <= UINT32_MAX) {
         size_t bytes = uints * 4;

         libagx_copy_uint(cmd, agx_1d((uint32_t)uints), launch_barrier, dst,
                          src);

         dst += bytes;
         src += bytes;
         size -= bytes;
      }
   }

   if (size) {
      libagx_copy_uchar(cmd, agx_1d(size), launch_barrier, dst, src);
   }

   cmd->state.xfer_global_store_recording = was_global_store;
   if (track_overlap)
      hk_xfer_overlap_end(cmd, was_overlap);
}

/* Buffer copy regions in one dispatch: the regions of one vkCmdCopyBuffer
 * call, and those of consecutive vkCmdCopyBuffer2 calls (hk_copy_pending).
 * vk_meta_copy_buffer_addresses() issues one dispatch per region; on G17P
 * each costs ~1.2-1.6 us of GPU time beyond its bytes (80 regions of 4 KiB
 * take ~100 us, the same bytes as one region ~6 us).
 *
 * The regions are uploaded as a table (struct hk_copy_region). Each region
 * gets the workgroups its bytes need, at 16 bytes per invocation, numbered
 * from its wg_start; a workgroup finds its region by a binary search over
 * wg_start. An invocation copies its 16 bytes with the widest accesses the
 * region's addresses allow, so regions of any alignment and size share the
 * dispatch, and the invocation holding the region's last bytes copies them
 * one by one.
 *
 * No source region of a copy command may overlap a destination region
 * (VUID-VkCopyBufferInfo2-pRegions-00117). A region that reads or writes
 * bytes another region of the batch writes, or writes bytes it reads, starts
 * a new batch (hk_copy_batch_conflicts()), so any order of a batch's
 * invocations writes the same bytes. */
struct hk_meta_copy_batch_key {
   enum hk_meta_object_key_type key_type;
};

struct hk_meta_copy_batch_push {
   uint64_t regions;
   uint32_t count;
};

static_assert((HK_COPY_BATCH_REGIONS & (HK_COPY_BATCH_REGIONS - 1)) == 0,
              "the region search halves the table");

static nir_def *
load_copy_region(nir_builder *b, nir_def *region, unsigned field,
                 unsigned bit_size)
{
   return nir_load_global_constant(b, 1, bit_size,
                                   nir_iadd_imm(b, region, field),
                                   .align_mul = bit_size / 8);
}

static void
copy_16B(nir_builder *b, nir_def *src, nir_def *dst, unsigned align)
{
   /* The backend splits the access to what the alignment allows
    * (mem_access_size_align_cb()). */
   nir_def *data = nir_load_global(b, 4, 32, src, .align_mul = align);
   nir_store_global(b, data, dst, .align_mul = align);
}

static nir_shader *
build_copy_batch_shader(const struct hk_device *dev,
                        const struct hk_meta_copy_batch_key *key)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "hk-meta-copy-batch");
   const uint32_t wg_size = vk_meta_buffer_access_wg_size(&dev->meta, 16);

   b.shader->info.workgroup_size[0] = wg_size;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *table = nir_load_push_constant(
      &b, 1, 64, zero, .base = offsetof(struct hk_meta_copy_batch_push, regions));
   nir_def *count = nir_load_push_constant(
      &b, 1, 32, zero, .base = offsetof(struct hk_meta_copy_batch_push, count));
   nir_def *wg = nir_channel(&b, nir_load_workgroup_id(&b), 0);

   /* The last region whose first workgroup is at most this one: k ends as
    * the number of regions after the first with wg_start <= wg. Uniform
    * across the workgroup, without a loop. */
   nir_def *k = zero;
   for (uint32_t step = HK_COPY_BATCH_REGIONS / 2; step; step /= 2) {
      nir_def *next = nir_iadd_imm(&b, k, step);
      nir_def *idx = nir_umin(&b, next, nir_iadd_imm(&b, count, -1));
      nir_def *region = nir_iadd(
         &b, table,
         nir_u2u64(&b, nir_imul_imm(&b, idx, sizeof(struct hk_copy_region))));
      nir_def *start = load_copy_region(
         &b, region, offsetof(struct hk_copy_region, wg_start), 32);
      k = nir_bcsel(&b, nir_iand(&b, nir_ult(&b, next, count),
                                 nir_uge(&b, wg, start)),
                    next, k);
   }

   nir_def *region = nir_iadd(
      &b, table, nir_u2u64(&b, nir_imul_imm(&b, k, sizeof(struct hk_copy_region))));
   nir_def *src = load_copy_region(&b, region,
                                   offsetof(struct hk_copy_region, src), 64);
   nir_def *dst = load_copy_region(&b, region,
                                   offsetof(struct hk_copy_region, dst), 64);
   nir_def *size = load_copy_region(&b, region,
                                    offsetof(struct hk_copy_region, size), 32);
   nir_def *wg_start = load_copy_region(
      &b, region, offsetof(struct hk_copy_region, wg_start), 32);

   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *offset = nir_imul_imm(
      &b, nir_iadd(&b, nir_imul_imm(&b, nir_isub(&b, wg, wg_start), wg_size),
                   lid),
      16);

   nir_push_if(&b, nir_ult(&b, offset, size));
   {
      nir_def *src_addr = nir_iadd(&b, src, nir_u2u64(&b, offset));
      nir_def *dst_addr = nir_iadd(&b, dst, nir_u2u64(&b, offset));
      nir_def *bytes = nir_isub(&b, size, offset);
      nir_def *align = nir_u2u32(&b, nir_ior(&b, src, dst));

      nir_push_if(&b, nir_uge_imm(&b, bytes, 16));
      {
         nir_push_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, align, 15), 0));
         copy_16B(&b, src_addr, dst_addr, 16);
         nir_push_else(&b, NULL);
         nir_push_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, align, 3), 0));
         copy_16B(&b, src_addr, dst_addr, 4);
         nir_push_else(&b, NULL);
         copy_16B(&b, src_addr, dst_addr, 1);
         nir_pop_if(&b, NULL);
         nir_pop_if(&b, NULL);
      }
      nir_push_else(&b, NULL);
      {
         /* The region's last bytes, fewer than 16. */
         for (unsigned i = 0; i < 15; ++i) {
            nir_push_if(&b, nir_ult(&b, nir_imm_int(&b, i), bytes));
            nir_def *byte = nir_load_global(&b, 1, 8, nir_iadd_imm(&b, src_addr, i),
                                            .align_mul = 1);
            nir_store_global(&b, byte, nir_iadd_imm(&b, dst_addr, i),
                             .align_mul = 1);
            nir_pop_if(&b, NULL);
         }
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);
   return b.shader;
}

static VkResult
get_copy_batch_pipeline(struct hk_device *dev,
                        const struct hk_meta_copy_batch_key *key,
                        VkPipelineLayout *layout_out, VkPipeline *pipeline_out)
{
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0,
      .size = sizeof(struct hk_meta_copy_batch_push),
   };
   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, NULL, &push_range, key, sizeof(*key), layout_out);
   if (unlikely(result != VK_SUCCESS))
      return result;

   VkPipeline cached = vk_meta_lookup_pipeline(&dev->meta, key, sizeof(*key));
   if (cached != VK_NULL_HANDLE) {
      *pipeline_out = cached;
      return VK_SUCCESS;
   }

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_copy_batch_shader(dev, key),
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_info,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *layout_out,
   };

   result = vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &info, key,
                                            sizeof(*key), pipeline_out);
   ralloc_free(nir_info.nir);
   return result;
}

static inline bool
hk_xfer_ranges_meet(uint64_t a_lo, uint64_t a_hi, uint64_t b_lo, uint64_t b_hi)
{
   return MAX2(a_lo, b_lo) < MIN2(a_hi, b_hi);
}

/* Starts a buffer copy, fill or update the application recorded. Vulkan orders
 * it after earlier commands only through a dependency, and every dependency
 * keeps or strengthens the ordering record of the last launch. With none in
 * between, the launch drops that record, as an application dispatch does
 * (agx_chip_elide_app_dispatch_barrier()), and runs beside the ones before it.
 *
 * Copies, fills and updates of which one writes bytes the other reads or writes
 * still run in the order they were recorded, with or without a dependency: the
 * later one keeps the record. As for hk_copy_batch_conflicts(), a second address
 * of the same memory does not count; only a dependency orders those.
 *
 * Returns the value for hk_xfer_overlap_end(). */
static bool
hk_xfer_overlap_begin(struct hk_cmd_buffer *cmd,
                      const struct hk_xfer_range *range)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_xfer_overlap *o = &cmd->xfer_overlap;
   struct hk_cs *cs = cmd->current_cs.cs;
   const bool agx2 =
      agx_chip_command_stream_generation(dev->dev.chip) ==
      AGX_CS_GENERATION_AGX2;
   bool open = cs && cs == o->cs &&
               (agx2 ? (cs->cdm_flush_pending &&
                        !cmd->state.cs.cdm_barrier_pending)
                     : (cs->current == cs->app_dispatch_end ||
                        cs->current == cs->overlap_precomp_end));

   if (open) {
      bool wait = o->count == HK_XFER_OVERLAP_MAX;
      for (uint32_t i = 0; i < o->count && !wait; ++i) {
         const struct hk_xfer_range *r = &o->ranges[i];
         wait = hk_xfer_ranges_meet(range->dst_lo, range->dst_hi, r->dst_lo,
                                    r->dst_hi) ||
                hk_xfer_ranges_meet(range->src_lo, range->src_hi, r->dst_lo,
                                    r->dst_hi) ||
                hk_xfer_ranges_meet(range->dst_lo, range->dst_hi, r->src_lo,
                                    r->src_hi);
      }
      if (wait) {
         if (agx2) {
            cmd->state.cs.cdm_barrier_pending = true;
            cmd->state.cs.cdm_barrier_full_needed = true;
            cmd->state.cs.cdm_barrier_war_only = false;
         } else {
            cs->app_dispatch_end = NULL;
            cs->overlap_precomp_end = NULL;
         }
         open = false;
      }
   }
   if (!open)
      o->count = 0;
   o->ranges[o->count++] = *range;

   const bool was_meta_overlap = cmd->state.meta_overlap;
   cmd->state.meta_overlap = true;
   return was_meta_overlap;
}

static void
hk_xfer_overlap_end(struct hk_cmd_buffer *cmd, bool was_meta_overlap)
{
   cmd->state.meta_overlap = was_meta_overlap;
   /* The launch may have started another stream. */
   cmd->xfer_overlap.cs = cmd->current_cs.cs;
}

/* Copies one range. overlap is as in struct hk_copy_batch. */
static void
hk_xfer_copy_addresses(struct hk_cmd_buffer *cmd, uint64_t src, uint64_t dst,
                       uint64_t size, bool overlap)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (agx_chip_is_agx2(dev->dev.chip) && overlap) {
      hk_cmd_copy(cmd, dst, src, size);
      return;
   }
   const bool was_global_store = cmd->state.xfer_global_store_recording;
   bool was_overlap = false;

   if (overlap) {
      was_overlap = hk_xfer_overlap_begin(
         cmd, &(struct hk_xfer_range){src, src + size, dst, dst + size});
   }
   cmd->state.xfer_global_store_recording = true;
   vk_meta_copy_buffer_addresses(&cmd->vk, &dev->meta, src, dst, size);
   cmd->state.xfer_global_store_recording = was_global_store;
   if (overlap)
      hk_xfer_overlap_end(cmd, was_overlap);
}

static void
hk_copy_batch_flush(struct hk_cmd_buffer *cmd, struct hk_copy_batch *batch)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const uint32_t count = batch->count, groups = batch->groups;
   const bool overlap = batch->overlap;
   const struct hk_xfer_range range = {
      batch->src_lo, batch->src_hi, batch->dst_lo, batch->dst_hi,
   };

   *batch = (struct hk_copy_batch){.overlap = overlap};
   if (!count)
      return;

   /* A lone region needs no table. */
   if (count == 1) {
      const struct hk_copy_region *r = &cmd->copy_regions[0];
      hk_xfer_copy_addresses(cmd, r->src, r->dst, r->size, overlap);
      return;
   }

   const struct hk_meta_copy_batch_key key = {
      .key_type = HK_META_OBJECT_KEY_BUFFER_COPY_BATCH,
   };
   const struct hk_meta_copy_batch_push push = {
      .regions = hk_pool_upload(cmd, cmd->copy_regions,
                                count * sizeof(struct hk_copy_region), 8),
      .count = count,
   };
   if (unlikely(!push.regions)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   VkPipelineLayout layout;
   VkPipeline pipeline;
   VkResult result = get_copy_batch_pipeline(dev, &key, &layout, &pipeline);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkCommandBuffer command_buffer = vk_command_buffer_to_handle(&cmd->vk);
   disp->CmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                         pipeline);
   disp->CmdPushConstants(command_buffer, layout, VK_SHADER_STAGE_COMPUTE_BIT,
                          0, sizeof(push), &push);
   const bool was_global_store = cmd->state.xfer_global_store_recording;
   const bool was_overlap = overlap && hk_xfer_overlap_begin(cmd, &range);
   cmd->state.xfer_global_store_recording = true;
   disp->CmdDispatch(command_buffer, groups, 1, 1);
   cmd->state.xfer_global_store_recording = was_global_store;
   if (overlap)
      hk_xfer_overlap_end(cmd, was_overlap);
}

static inline bool
hk_ranges_overlap(uint64_t a, uint64_t b, uint64_t size_a, uint64_t size_b)
{
   return a < b + size_b && b < a + size_a;
}

/* Sorted, coalesced [lo, hi) dst intervals for the currently open copy batch
 * live immediately after the region table in the same allocation so no extra
 * pointer or teardown site is needed. */
static inline struct hk_copy_interval *
hk_copy_batch_dst_intervals(const struct hk_cmd_buffer *cmd)
{
   static_assert(sizeof(struct hk_copy_region) %
                    alignof(struct hk_copy_interval) == 0,
                 "hk_copy_interval must be aligned after hk_copy_region");
   return (struct hk_copy_interval *)(cmd->copy_regions + HK_COPY_BATCH_REGIONS);
}

static inline bool
hk_copy_intervals_overlap(const struct hk_copy_interval *ivs, uint32_t count,
                          uint64_t lo, uint64_t hi)
{
   uint32_t l = 0, r = count;
   while (l < r) {
      const uint32_t mid = l + ((r - l) >> 1);
      if (ivs[mid].hi <= lo)
         l = mid + 1;
      else
         r = mid;
   }
   return l < count && ivs[l].lo < hi;
}

/* Insert [lo, hi) known to be disjoint from every interval in ivs[0..*count-1],
 * keeping ivs sorted and coalescing touching neighbors. */
static inline void
hk_copy_intervals_insert_disjoint(struct hk_copy_interval *ivs,
                                  uint32_t *count_io, uint64_t lo, uint64_t hi)
{
   uint32_t n = *count_io;
   if (n > 0) {
      if (lo == ivs[n - 1].hi) {
         ivs[n - 1].hi = hi;
         return;
      }
      if (lo > ivs[n - 1].hi) {
         ivs[n] = (struct hk_copy_interval){.lo = lo, .hi = hi};
         *count_io = n + 1;
         return;
      }
   }

   uint32_t l = 0, r = n;
   while (l < r) {
      const uint32_t mid = l + ((r - l) >> 1);
      if (ivs[mid].hi <= lo)
         l = mid + 1;
      else
         r = mid;
   }

   const bool merge_left = l > 0 && ivs[l - 1].hi == lo;
   const bool merge_right = l < n && ivs[l].lo == hi;
   if (merge_left && merge_right) {
      ivs[l - 1].hi = ivs[l].hi;
      if (l + 1 < n) {
         memmove(&ivs[l], &ivs[l + 1],
                 (n - l - 1) * sizeof(struct hk_copy_interval));
      }
      *count_io = n - 1;
   } else if (merge_left) {
      ivs[l - 1].hi = hi;
   } else if (merge_right) {
      ivs[l].lo = lo;
   } else {
      if (l < n) {
         memmove(&ivs[l + 1], &ivs[l],
                 (n - l) * sizeof(struct hk_copy_interval));
      }
      ivs[l] = (struct hk_copy_interval){.lo = lo, .hi = hi};
      *count_io = n + 1;
   }
}

/* A region whose dst overlaps the batch's src bounding box (WAR hazard) is
 * checked against each queued src while the batch holds at most this many;
 * past it the region starts a new batch, keeping WAR checks bounded. */
#define HK_COPY_BATCH_SCAN 256

/* The region writes bytes a queued region reads or writes, or reads bytes a
 * queued region writes: the two must stay in order. */
static bool
hk_copy_batch_conflicts(const struct hk_cmd_buffer *cmd,
                        const struct hk_copy_batch *batch, uint64_t src,
                        uint64_t dst, uint64_t size)
{
   const uint64_t src_end = src + size;
   const uint64_t dst_end = dst + size;
   const bool dst_in_dst = dst < batch->dst_hi && batch->dst_lo < dst_end;
   const bool src_in_dst = src < batch->dst_hi && batch->dst_lo < src_end;
   const bool dst_in_src = dst < batch->src_hi && batch->src_lo < dst_end;

   if (!dst_in_dst && !src_in_dst && !dst_in_src)
      return false;

   const struct hk_copy_interval *ivs = hk_copy_batch_dst_intervals(cmd);
   if (dst_in_dst &&
       hk_copy_intervals_overlap(ivs, batch->dst_interval_count, dst, dst_end))
      return true;
   if (src_in_dst &&
       hk_copy_intervals_overlap(ivs, batch->dst_interval_count, src, src_end))
      return true;

   if (!dst_in_src)
      return false;

   if (batch->count > HK_COPY_BATCH_SCAN)
      return true;

   for (unsigned i = 0; i < batch->count; i++) {
      const struct hk_copy_region *q = &cmd->copy_regions[i];
      if (hk_ranges_overlap(dst, q->src, size, q->size))
         return true;
   }
   return false;
}

static uint32_t
hk_copy_groups(const struct hk_cmd_buffer *cmd, uint64_t size)
{
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   return DIV_ROUND_UP(size, vk_meta_buffer_access_wg_size(&dev->meta, 16) * 16);
}

/* The region can join the open batch: the table and the dispatch have room
 * and it does not conflict with a queued region, so overlapping regions keep
 * their order. */
bool
hk_copy_batch_fits(const struct hk_cmd_buffer *cmd,
                   const struct hk_copy_batch *batch, uint64_t src,
                   uint64_t dst, uint64_t size)
{
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   return !batch->count ||
          (batch->count < HK_COPY_BATCH_REGIONS &&
           (uint64_t)batch->groups + hk_copy_groups(cmd, size) <=
              dev->vk.physical->properties.maxComputeWorkGroupCount[0] &&
           !hk_copy_batch_conflicts(cmd, batch, src, dst, size));
}

/* Larger regions gain nothing from a batch: vk_meta copies them. This keeps
 * the shader's 32-bit offsets from wrapping. */
#define HK_COPY_BATCH_MAX_SIZE (1u << 30)

/* The batch region table and trailing dst-interval array, allocated with the
 * first batched region. If the allocation fails, callers copy each region on
 * its own instead. */
static bool
hk_copy_regions_alloc(struct hk_cmd_buffer *cmd)
{
   if (likely(cmd->copy_regions))
      return true;

   cmd->copy_regions = malloc(
      HK_COPY_BATCH_REGIONS *
      (sizeof(struct hk_copy_region) + sizeof(struct hk_copy_interval)));
   return cmd->copy_regions != NULL;
}

/* Appends a region already verified to fit in `batch` via hk_copy_batch_fits()
 * (or into an empty batch) with `cmd->copy_regions` allocated. */
void
hk_copy_batch_append_unchecked(struct hk_cmd_buffer *cmd,
                               struct hk_copy_batch *batch, uint64_t src,
                               uint64_t dst, uint64_t size)
{
   assert(size > 0 && size <= HK_COPY_BATCH_MAX_SIZE);
   assert(cmd->copy_regions != NULL);
   assert(batch->count < HK_COPY_BATCH_REGIONS);
   const uint32_t i = batch->count++;
   cmd->copy_regions[i] = (struct hk_copy_region){
      .src = src,
      .dst = dst,
      .size = size,
      .wg_start = batch->groups,
   };
   batch->groups += hk_copy_groups(cmd, size);
   if (!i) {
      batch->src_lo = src;
      batch->src_hi = src + size;
      batch->dst_lo = dst;
      batch->dst_hi = dst + size;
      hk_copy_batch_dst_intervals(cmd)[0] = (struct hk_copy_interval){
         .lo = dst,
         .hi = dst + size,
      };
      batch->dst_interval_count = 1;
   } else {
      batch->src_lo = MIN2(batch->src_lo, src);
      batch->src_hi = MAX2(batch->src_hi, src + size);
      batch->dst_lo = MIN2(batch->dst_lo, dst);
      batch->dst_hi = MAX2(batch->dst_hi, dst + size);
      hk_copy_intervals_insert_disjoint(hk_copy_batch_dst_intervals(cmd),
                                        &batch->dst_interval_count, dst,
                                        dst + size);
   }
}

/* Queues one region, dispatching the open batch first when the region
 * cannot join it (hk_copy_batch_fits()). */
static void
hk_copy_batch_add(struct hk_cmd_buffer *cmd, struct hk_copy_batch *batch,
                  uint64_t src, uint64_t dst, uint64_t size)
{
   if (!size)
      return;

   /* Every batch keeps its regions in the command buffer's table: one
    * other than the queue's is only built while the queue is empty. */
   assert(batch == &cmd->copy_pending.batch || !cmd->copy_pending.batch.count);
   if (size > HK_COPY_BATCH_MAX_SIZE || !hk_copy_regions_alloc(cmd)) {
      hk_copy_batch_flush(cmd, batch);
      hk_xfer_copy_addresses(cmd, src, dst, size, batch->overlap);
      return;
   }

   if (!hk_copy_batch_fits(cmd, batch, src, dst, size))
      hk_copy_batch_flush(cmd, batch);

   hk_copy_batch_append_unchecked(cmd, batch, src, dst, size);
}

struct hk_meta_sparse_copy_batch_key {
   enum hk_meta_object_key_type key_type;
};
static_assert(sizeof(struct hk_meta_sparse_copy_batch_key) == 4,
              "sparse copy batch key must have no padding");

struct hk_meta_sparse_copy_batch_push {
   uint64_t regions;
   uint64_t map_addr;
   uint64_t resource_base;
   uint32_t count;
   uint32_t pad;
};
static_assert(sizeof(struct hk_meta_sparse_copy_batch_push) == 32,
              "sparse copy batch push data must be tightly packed");

/* Multi-region residency-guarded buffer copy batch for sparse source buffers
 * within one vkCmdCopyBuffer2 call. All regions share the same src_buffer
 * residency map, and each 1024 B workgroup derives workgroup-uniform residency
 * bits for its 1..2 touched 16 KiB pages so resident workgroups take the
 * unguarded 16 B copy path without per-thread bitmap loads. */
static nir_shader *
build_sparse_copy_batch_shader(const struct hk_device *dev)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "hk-meta-sparse-copy-batch");
   const uint32_t wg_size = vk_meta_buffer_access_wg_size(&dev->meta, 16);
   const uint32_t wg_bytes = wg_size * 16;
   assert(wg_bytes <= AIL_PAGESIZE);

   b.shader->info.workgroup_size[0] = wg_size;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *table = nir_load_push_constant(
      &b, 1, 64, zero,
      .base = offsetof(struct hk_meta_sparse_copy_batch_push, regions));
   nir_def *count = nir_load_push_constant(
      &b, 1, 32, zero,
      .base = offsetof(struct hk_meta_sparse_copy_batch_push, count));
   nir_def *wg = nir_channel(&b, nir_load_workgroup_id(&b), 0);

   nir_def *k = zero;
   for (uint32_t step = HK_COPY_BATCH_REGIONS / 2; step; step /= 2) {
      nir_def *next = nir_iadd_imm(&b, k, step);
      nir_def *idx = nir_umin(&b, next, nir_iadd_imm(&b, count, -1));
      nir_def *region = nir_iadd(
         &b, table,
         nir_u2u64(&b, nir_imul_imm(&b, idx, sizeof(struct hk_copy_region))));
      nir_def *start = load_copy_region(
         &b, region, offsetof(struct hk_copy_region, wg_start), 32);
      k = nir_bcsel(&b, nir_iand(&b, nir_ult(&b, next, count),
                                 nir_uge(&b, wg, start)),
                    next, k);
   }

   nir_def *region = nir_iadd(
      &b, table,
      nir_u2u64(&b, nir_imul_imm(&b, k, sizeof(struct hk_copy_region))));
   nir_def *src = load_copy_region(&b, region,
                                   offsetof(struct hk_copy_region, src), 64);
   nir_def *dst = load_copy_region(&b, region,
                                   offsetof(struct hk_copy_region, dst), 64);
   nir_def *size = load_copy_region(&b, region,
                                    offsetof(struct hk_copy_region, size), 32);
   nir_def *wg_start = load_copy_region(
      &b, region, offsetof(struct hk_copy_region, wg_start), 32);

   nir_def *wg_off = nir_imul_imm(&b, nir_isub(&b, wg, wg_start), wg_bytes);
   nir_def *wg_last =
      nir_iadd_imm(&b, nir_umin(&b, nir_iadd_imm(&b, wg_off, wg_bytes), size),
                   -1);

   nir_def *src_map_addr = nir_load_push_constant(
      &b, 1, 64, zero,
      .base = offsetof(struct hk_meta_sparse_copy_batch_push, map_addr));
   nir_def *src_resource_base = nir_load_push_constant(
      &b, 1, 64, zero,
      .base = offsetof(struct hk_meta_sparse_copy_batch_push, resource_base));
   struct hk_sparse_wg_residency src_wg = hk_build_sparse_wg_pages(
      &b, nir_iadd(&b, src, nir_u2u64(&b, wg_off)),
      nir_iadd(&b, src, nir_u2u64(&b, wg_last)), src_map_addr,
      src_resource_base);

   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *offset = nir_iadd(&b, wg_off, nir_imul_imm(&b, lid, 16));

   nir_push_if(&b, nir_ult(&b, offset, size));
   {
      nir_def *src_addr = nir_iadd(&b, src, nir_u2u64(&b, offset));
      nir_def *dst_addr = nir_iadd(&b, dst, nir_u2u64(&b, offset));
      nir_def *bytes = nir_isub(&b, size, offset);
      nir_def *align = nir_u2u32(&b, nir_ior(&b, src, dst));

      /* When the whole workgroup is resident on the sparse source (the common
       * case), skip per-thread page-straddle math and zero-page selection. */
      nir_def *imm_false = nir_imm_false(&b);
      nir_if *nif = nir_push_if(&b, nir_inot(&b, src_wg.all));
      nif->control = nir_selection_control_dont_flatten;
      nir_def *src_rel = nir_isub(&b, src_addr, src_resource_base);
      nir_def *src_in_page =
         nir_iand_imm(&b, nir_u2u32(&b, src_rel), AIL_PAGESIZE - 1);
      nir_def *strad = nir_ugt_imm(&b, src_in_page, AIL_PAGESIZE - 16);
      nir_def *page = nir_ushr_imm(&b, src_rel, 14);
      nir_def *res =
         nir_bcsel(&b, nir_ieq(&b, page, src_wg.p0), src_wg.r0, src_wg.r1);
      nir_def *addr = nir_bcsel(&b, res, src_addr,
                                nir_imm_int64(&b, AGX_ZERO_PAGE_ADDRESS));
      nir_pop_if(&b, nif);
      nir_def *src_straddles = nir_if_phi(&b, strad, imm_false);
      nir_def *load_addr = nir_if_phi(&b, addr, src_addr);

      nir_def *fast_16B =
         nir_iand(&b, nir_uge_imm(&b, bytes, 16), nir_inot(&b, src_straddles));
      nir_push_if(&b, fast_16B);
      {
         nir_push_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, align, 15), 0));
         copy_16B(&b, load_addr, dst_addr, 16);
         nir_push_else(&b, NULL);
         nir_push_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, align, 3), 0));
         copy_16B(&b, load_addr, dst_addr, 4);
         nir_push_else(&b, NULL);
         copy_16B(&b, load_addr, dst_addr, 1);
         nir_pop_if(&b, NULL);
         nir_pop_if(&b, NULL);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *n = nir_umin(&b, bytes, nir_imm_int(&b, 16));
         nir_variable *iv =
            nir_local_variable_create(b.impl, glsl_uint_type(), "i");
         nir_store_var(&b, iv, zero, 1);
         nir_loop *tail_loop = nir_push_loop(&b);
         tail_loop->control = nir_loop_control_dont_unroll;
         {
            nir_def *i = nir_load_var(&b, iv);
            nir_push_if(&b, nir_uge(&b, i, n));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, NULL);

            nir_def *i64 = nir_u2u64(&b, i);
            nir_def *byte_dst = nir_iadd(&b, dst_addr, i64);
            nir_def *byte_src = nir_iadd(&b, src_addr, i64);
            nir_def *byte_src_res = nir_ior(
               &b, src_wg.all,
               hk_sparse_wg_addr_resident(&b, &src_wg, byte_src,
                                          src_resource_base));
            nir_def *load_byte_addr =
               nir_bcsel(&b, byte_src_res, byte_src,
                         nir_imm_int64(&b, AGX_ZERO_PAGE_ADDRESS));
            nir_def *byte = nir_load_global(&b, 1, 8, load_byte_addr,
                                            .align_mul = 1);
            nir_store_global(&b, byte, byte_dst, .align_mul = 1);

            nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
         }
         nir_pop_loop(&b, tail_loop);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   return b.shader;
}

static VkResult
get_sparse_copy_batch_pipeline(struct hk_device *dev,
                               const struct hk_meta_sparse_copy_batch_key *key,
                               VkPipelineLayout *layout_out,
                               VkPipeline *pipeline_out)
{
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0,
      .size = sizeof(struct hk_meta_sparse_copy_batch_push),
   };
   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, NULL, &push_range, key, sizeof(*key), layout_out);
   if (unlikely(result != VK_SUCCESS))
      return result;

   VkPipeline cached = vk_meta_lookup_pipeline(&dev->meta, key, sizeof(*key));
   if (cached != VK_NULL_HANDLE) {
      *pipeline_out = cached;
      return VK_SUCCESS;
   }

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_sparse_copy_batch_shader(dev),
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_info,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *layout_out,
   };

   result = vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &info, key,
                                            sizeof(*key), pipeline_out);
   ralloc_free(nir_info.nir);
   return result;
}

static void
hk_sparse_copy_batch_flush(struct hk_cmd_buffer *cmd,
                           struct hk_copy_batch *batch,
                           struct hk_buffer *src_buffer)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const uint32_t count = batch->count, groups = batch->groups;
   const bool overlap = batch->overlap;
   const struct hk_xfer_range range = {
      batch->src_lo, batch->src_hi, batch->dst_lo, batch->dst_hi,
   };

   *batch = (struct hk_copy_batch){.overlap = overlap};
   if (!count)
      return;

   /* A lone region needs no table and takes the preamble-windowed fast path. */
   if (count == 1) {
      const struct hk_copy_region *r = &cmd->copy_regions[0];
      hk_g17p_sparse_buffer_copy_region(cmd, src_buffer, r->src, r->dst,
                                        r->size, overlap);
      return;
   }

   assert(agx_chip_agx3_path(dev->dev.chip) && src_buffer->sparse_map);

   const struct hk_meta_sparse_copy_batch_key key = {
      .key_type = HK_META_OBJECT_KEY_SPARSE_BUFFER_COPY_BATCH,
   };
   const struct hk_meta_sparse_copy_batch_push push = {
      .regions = hk_pool_upload(cmd, cmd->copy_regions,
                                count * sizeof(struct hk_copy_region), 8),
      .map_addr = hk_buffer_sparse_map_addr(src_buffer) +
                  sizeof(struct hk_sparse_buffer_map_header),
      .resource_base = src_buffer->va->addr,
      .count = count,
   };
   if (unlikely(!push.regions)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   VkPipelineLayout layout;
   VkPipeline pipeline;
   VkResult result =
      get_sparse_copy_batch_pipeline(dev, &key, &layout, &pipeline);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkCommandBuffer command_buffer = vk_command_buffer_to_handle(&cmd->vk);
   disp->CmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                         pipeline);
   disp->CmdPushConstants(command_buffer, layout, VK_SHADER_STAGE_COMPUTE_BIT,
                          0, sizeof(push), &push);
   const bool was_global_store = cmd->state.xfer_global_store_recording;
   const bool was_overlap = overlap && hk_xfer_overlap_begin(cmd, &range);
   cmd->state.xfer_global_store_recording = true;
   disp->CmdDispatch(command_buffer, groups, 1, 1);
   cmd->state.xfer_global_store_recording = was_global_store;
   if (overlap)
      hk_xfer_overlap_end(cmd, was_overlap);
}

/* Cap sparse multi-region batching at 64 KiB per region: smaller regions
 * (including DX12 64 KiB sparse tiles and small staging chunks) are launch-
 * bound and gain heavily from collapsing N dispatches into 1, whereas larger
 * regions run enough threads that the batch shader's 10-step region search and
 * per-thread workgroup-page lookups outweigh one overlapped CDM launch. Regions
 * above this cutoff take the lean preamble-windowed (<= 32 pages) or indexed
 * general shader and still overlap via hk_xfer_overlap_begin(). */
#define HK_SPARSE_COPY_BATCH_MAX_SIZE (64u << 10)
static_assert(HK_SPARSE_COPY_BATCH_MAX_SIZE <= HK_COPY_BATCH_MAX_SIZE,
              "sparse copy batch cap must stay within 32-bit batch offsets");

static void
hk_sparse_copy_batch_add(struct hk_cmd_buffer *cmd, struct hk_copy_batch *batch,
                         struct hk_buffer *src_buffer, uint64_t src,
                         uint64_t dst, uint64_t size)
{
   if (!size)
      return;

   assert(batch != &cmd->copy_pending.batch && !cmd->copy_pending.batch.count);
   const bool src_in_bounds =
      hk_sparse_compute_window(src_buffer, src, size).in_bounds;
   if (size > HK_SPARSE_COPY_BATCH_MAX_SIZE || size > UINT64_MAX - src ||
       size > UINT64_MAX - dst || !src_in_bounds ||
       !hk_copy_regions_alloc(cmd)) {
      hk_sparse_copy_batch_flush(cmd, batch, src_buffer);
      hk_g17p_sparse_buffer_copy_region(cmd, src_buffer, src, dst, size,
                                        batch->overlap);
      return;
   }

   if (!hk_copy_batch_fits(cmd, batch, src, dst, size))
      hk_sparse_copy_batch_flush(cmd, batch, src_buffer);

   hk_copy_batch_append_unchecked(cmd, batch, src, dst, size);
}

static bool
hk_g17p_buffer_pbe_supported(const struct hk_device *dev,
                             const struct hk_buffer *buffer,
                             uint64_t address, uint64_t offset,
                             uint64_t size, uint64_t min_size,
                             struct hk_native_pbe_descriptor *pbe)
{
   const struct hk_physical_device *pdev =
      (const struct hk_physical_device *)dev->vk.physical;
   if (!hk_native_pbe_hardware_supported(
          agx_chip_descriptor_generation(dev->dev.chip)) ||
       buffer->va ||
       size < min_size || ((address | offset | size) & 15) ||
       !address || size > UINT64_MAX - address ||
       size / 16 > pdev->vk.properties.maxTexelBufferElements)
      return false;

   /* Match CreateBufferView's ordinary RGBA32_UINT linear PBE. Let the
    * existing codec prove address, stride and dimension representability. */
   struct AGX_PBE semantic = {AGX_PBE_header};
   semantic.dimension = AGX_TEXTURE_DIMENSION_2D;
   semantic.layout = AGX_LAYOUT_LINEAR;
   semantic.channels = AGX_CHANNELS_R32G32B32A32;
   semantic.type = AGX_TEXTURE_TYPE_UINT;
   semantic.swizzle_r = 0;
   semantic.swizzle_g = 1;
   semantic.swizzle_b = 2;
   semantic.swizzle_a = 3;
   semantic.buffer = address;
   semantic.width = AGX_TEXTURE_BUFFER_WIDTH;
   semantic.height = DIV_ROUND_UP(size / 16, AGX_TEXTURE_BUFFER_WIDTH);
   semantic.stride = AGX_TEXTURE_BUFFER_WIDTH * 16 - 4;
   semantic.layers = 1;
   semantic.levels = 1;
   const unsigned generation = agx_chip_descriptor_generation(dev->dev.chip);
   if (!hk_pack_native_pbe(generation, pbe, &semantic))
      return false;

   /* The last stored texel must stay in the codec's supported address domain
    * too; size and address were already checked for alignment and overflow. */
   semantic.buffer = address + size - 16;
   struct hk_native_pbe_descriptor last;
   return hk_pack_native_pbe(generation, &last, &semantic);
}

/* Separate minimum transfer sizes for AGX3/M5 PBE buffer policies.
 *
 * Fill is write-only and wins once the destination fills most of SLC
 * (>= 32 MiB) on G17P and M5. Copy touches both source and destination
 * (2 * size) and is gated by agx_chip_pbe_queued_buffer_copy(): >= 32 MiB
 * (64 MiB combined) strictly exceeds SLC and wins on chips whose queued PBE
 * buffer copies do not serialize (G17C: +11.5% at d=8, parity at d=1/4,
 * avoiding the 24-28 MiB SLC-edge regression; G17G: -2.5% GPU time per
 * 64 MiB copy at d=1/4/8, +5% at d=8; G16G: -1.1% to -2.4% across 32/64 MiB
 * at d=1/4/8 with zero serialization; G15G: -0.2% to -0.6% across 32/64 MiB
 * at d=1/4/8 at ~94.3 GB/s DRAM saturation with zero serialization;
 * G15S: -8.1% to -10.0% across 32/64 MiB
 * at d=1/4/8 with zero serialization; G17S: -0.87% at 32 MiB d=8 and parity
 * to -0.22% at 64 MiB d=1/4/8 at ~277.7 GB/s R+W DRAM saturation with zero
 * serialization; G17P on a 20-core M4 Pro: +4.9% / +6.5% / +8.0% at
 * d=4/8/16, parity at d=1). The 5-core A18 Pro (also G17P) serializes queued
 * PBE copies on uncached destinations (-2.27% / -7.14% at d=4/8 on drm/asahi),
 * so uncached copies still require HK_PBE_QUEUED_COPY_MIN_CORES active GPU
 * cores; every chip measured with at least 8 gains. When the destination is
 * mapped GPU-cached (DRM_AURORA_VM_PROT_CACHED) on drm/aurora, however,
 * compute stores trigger GPU L2 + SLC write-allocate/RFO thrashing on
 * small-SLC single-MCC chips (+25% slower at 64 MiB on 5-core G17P), so
 * GPU-cached destinations take the PBE write-bypass path even below
 * HK_PBE_QUEUED_COPY_MIN_CORES. */
#define HK_G17P_FILL_PBE_MIN_SIZE (32u << 20)
#define HK_G17P_COPY_PBE_MIN_SIZE (32u << 20)
#define HK_PBE_QUEUED_COPY_MIN_CORES 8u

static bool
hk_pbe_queued_buffer_copy(const struct hk_device *dev,
                          const struct hk_buffer *dst_buffer)
{
   if (!agx_chip_pbe_queued_buffer_copy(dev->dev.chip))
      return false;

   if (agx_get_num_cores(&dev->dev) >= HK_PBE_QUEUED_COPY_MIN_CORES)
      return true;

   return dev->dev.aurora_v2 != NULL && dst_buffer != NULL &&
          dst_buffer->gpu_cached;
}

/* Large buffer-to-buffer copies whose combined source+destination working set
 * exceeds SLC benefit from writing the destination through a linear
 * RGBA32_UINT PBE storage texel buffer: PBE stores bypass L2 write-allocate
 * / RFO traffic, leaving more cache capacity for source reads and overlapping
 * copies. */
static void
hk_g17p_copy_buffer_pbe(struct hk_cmd_buffer *cmd, uint64_t src_addr,
                        VkBuffer dst_buffer, uint64_t dst_addr,
                        VkDeviceSize dst_offset, VkDeviceSize size,
                        const struct hk_native_pbe_descriptor *expected)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const uint32_t key = HK_META_OBJECT_KEY_G17P_BUFFER_COPY_PBE;
   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo desc_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   /* Alternate the sweep direction from one recorded copy to the next,
    * matching hk_g17p_fill_buffer_pbe(). When consecutive large copies cover
    * the same lines, each pass starts on the lines the previous one touched
    * last so SLC locality is preserved instead of thrashing from index 0. */
   const struct {
      uint64_t src_addr;
      uint32_t elements;
      uint32_t reverse;
   } push = {src_addr, size / 16, p_atomic_inc_return(&dev->g17p_copies) & 1};
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(push),
   };
   VkPipelineLayout layout;
   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, &desc_info, &push_range,
      &key, sizeof(key), &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   VkPipeline pipeline = vk_meta_lookup_pipeline(&dev->meta, &key, sizeof(key));
   if (pipeline == VK_NULL_HANDLE) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "hk-meta-copy-buffer-pbe");
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_variable *image = nir_variable_create(
         b.shader, nir_var_image,
         glsl_image_type(GLSL_SAMPLER_DIM_BUF, false, GLSL_TYPE_UINT), "dest");
      image->data.descriptor_set = 0;
      image->data.binding = 0;
      image->data.image.format = PIPE_FORMAT_R32G32B32A32_UINT;
      image->data.access = ACCESS_NON_READABLE;
      nir_def *index = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *src = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0));
      nir_def *elements = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8));
      nir_def *reverse = nir_ine_imm(
         &b, nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 12)), 0);
      nir_push_if(&b, nir_ult(&b, index, elements));
      nir_def *texel = nir_bcsel(
         &b, reverse, nir_isub(&b, nir_iadd_imm(&b, elements, -1), index),
         index);
      nir_def *addr = nir_iadd(&b, src, nir_ishl_imm(&b, nir_u2u64(&b, texel), 4));
      nir_def *val =
         nir_load_global(&b, 4, 32, addr, .align_mul = 16, .align_offset = 0);
      nir_image_deref_store(
         &b, &nir_build_deref_var(&b, image)->def, nir_pad_vec4(&b, texel),
         nir_imm_int(&b, 0), val, nir_imm_int(&b, 0),
         .image_dim = GLSL_SAMPLER_DIM_BUF, .image_array = false,
         .format = PIPE_FORMAT_R32G32B32A32_UINT, .src_type = nir_type_uint32);
      nir_pop_if(&b, NULL);

      const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
         .nir = b.shader,
      };
      const VkComputePipelineCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = &nir_info,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .pName = "main",
         },
         .layout = layout,
      };
      result = vk_meta_create_compute_pipeline(
         &dev->vk, &dev->meta, &info, &key, sizeof(key), &pipeline);
      ralloc_free(b.shader);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return;
      }
   }

   const VkBufferViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
      .buffer = dst_buffer,
      .format = VK_FORMAT_R32G32B32A32_UINT,
      .offset = dst_offset,
      .range = size,
   };
   VkBufferView view;
   result = vk_meta_create_buffer_view(&cmd->vk, &dev->meta, &view_info, &view);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   VK_FROM_HANDLE(hk_buffer_view, native_view, view);
   if (memcmp(&native_view->pbe, expected, sizeof(*expected)) != 0) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FORMAT_NOT_SUPPORTED);
      return;
   }

   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
      .pTexelBufferView = &view,
   };
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkCommandBuffer cb = vk_command_buffer_to_handle(&cmd->vk);
   disp->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   disp->CmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                 layout, 0, 1, &write);
   disp->CmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT,
                          0, sizeof(push), &push);
   hk_meta_reserve_compute_attachment(cmd, dst_addr, size);
   disp->CmdDispatch(cb, DIV_ROUND_UP(push.elements, 256), 1, 1);

   if (cmd->current_cs.cs) {
      hk_drm_attachment_set_add(&cmd->current_cs.cs->compute_attachments,
                                dst_addr, size);
   }
}

static void
hk_xfer_copybuffer2_range(struct hk_cmd_buffer *cmd,
                          struct hk_copy_batch *batch,
                          struct hk_buffer *src_buffer,
                          struct hk_buffer *dst_buffer,
                          VkBuffer dst_handle,
                          uint64_t src, uint64_t dst,
                          VkDeviceSize dst_offset, VkDeviceSize size)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (src_buffer->sparse_map) {
      hk_sparse_copy_batch_add(cmd, batch, src_buffer, src, dst, size);
      return;
   }

   struct hk_native_pbe_descriptor pbe;
   if (hk_pbe_queued_buffer_copy(dev, dst_buffer) &&
       src && (src & 15) == 0 && size <= UINT64_MAX - src &&
       hk_g17p_buffer_pbe_supported(dev, dst_buffer, dst, dst_offset,
                                    size, HK_G17P_COPY_PBE_MIN_SIZE, &pbe) &&
       (dst + size <= src || src + size <= dst)) {
      hk_copy_batch_flush(cmd, batch);
      hk_g17p_copy_buffer_pbe(cmd, src, dst_handle, dst, dst_offset, size,
                              &pbe);
      return;
   }

   hk_copy_batch_add(cmd, batch, src, dst, size);
}

static void
hk_xfer_copybuffer2(VkCommandBuffer commandBuffer, const VkCopyBufferInfo2 *info)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   VK_FROM_HANDLE(hk_buffer, src_buffer, info->srcBuffer);
   VK_FROM_HANDLE(hk_buffer, dst_buffer, info->dstBuffer);

   if (agx_chip_agx3_path(dev->dev.chip) ||
       (agx_chip_is_agx2(dev->dev.chip) && !src_buffer->sparse_map &&
        info->regionCount > 1)) {
      const bool src_sparse = src_buffer->sparse_map != NULL;
      const bool was_xfer_upload = cmd->state.xfer_upload_recording;
      cmd->state.xfer_upload_recording = true;
      struct hk_meta_save save;
      hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      struct hk_copy_batch batch = {.overlap = true};
      /* Coalesce consecutive contiguous regions before bulk/tail splitting,
       * PBE admission, or batching, and retain the aligned 16-byte bulk path
       * even when the merged region has a scalar tail. */
      for (unsigned i = 0; i < info->regionCount; ) {
         VkBufferCopy2 region = info->pRegions[i++];
         if (!region.size)
            continue;
         while (i < info->regionCount) {
            if (!info->pRegions[i].size) {
               i++;
               continue;
            }
            if (!hk_copy_buffer_can_coalesce(&region, &info->pRegions[i]))
               break;
            region.size += info->pRegions[i].size;
            i++;
         }
         uint64_t src = hk_buffer_address_rw(src_buffer, region.srcOffset);
         uint64_t dst = vk_meta_buffer_address(
            &dev->vk, info->dstBuffer, region.dstOffset, region.size);
         if (!src_sparse && region.size > 16 && ((src | dst) & 15) == 0 &&
             (region.size & 15) != 0) {
            const VkDeviceSize tail = region.size & 15;
            region.size -= tail;
            hk_xfer_copybuffer2_range(cmd, &batch, src_buffer, dst_buffer,
                                      info->dstBuffer, src, dst,
                                      region.dstOffset, region.size);
            src += region.size;
            dst += region.size;
            region.dstOffset += region.size;
            region.size = tail;
         }
         hk_xfer_copybuffer2_range(cmd, &batch, src_buffer, dst_buffer,
                                   info->dstBuffer, src, dst,
                                   region.dstOffset, region.size);
      }
      if (src_sparse)
         hk_sparse_copy_batch_flush(cmd, &batch, src_buffer);
      else
         hk_copy_batch_flush(cmd, &batch);
      hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      cmd->state.xfer_upload_recording = was_xfer_upload;
      return;
   }

   for (unsigned i = 0; i < info->regionCount; ) {
      VkBufferCopy2 region = info->pRegions[i++];
      if (!region.size)
         continue;
      while (i < info->regionCount) {
         if (!info->pRegions[i].size) {
            i++;
            continue;
         }
         if (!hk_copy_buffer_can_coalesce(&region, &info->pRegions[i]))
            break;
         region.size += info->pRegions[i].size;
         i++;
      }
      uint64_t src = hk_buffer_address_ro(src_buffer, region.srcOffset);
      uint64_t dst = vk_meta_buffer_address(&dev->vk, info->dstBuffer,
                                            region.dstOffset, region.size);
      struct hk_native_pbe_descriptor pbe;
      if (hk_pbe_queued_buffer_copy(dev, dst_buffer) && !src_buffer->va &&
          !src_buffer->sparse_map && src && (src & 15) == 0 &&
          region.size <= UINT64_MAX - src &&
          hk_g17p_buffer_pbe_supported(dev, dst_buffer, dst, region.dstOffset,
                                       region.size, HK_G17P_COPY_PBE_MIN_SIZE,
                                       &pbe) &&
          (dst + region.size <= src || src + region.size <= dst)) {
         struct hk_meta_save save;
         hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
         hk_g17p_copy_buffer_pbe(cmd, src, info->dstBuffer, dst,
                                 region.dstOffset, region.size, &pbe);
         hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
         continue;
      }
      hk_cmd_copy(cmd, dst, src, region.size);
   }
}

static bool
hk_copy_requires_gfx(struct hk_image *img)
{
   return img->vk.samples > 1 && img->planes[0].layout.compressed;
}

/* The VkFormat of the plane an aspect selects. Single-plane images are their
 * own plane; a multi-planar image's aspect picks one of the ycbcr planes,
 * which is the format the copy will actually render into. */
static VkFormat
hk_g17p_copy_plane_format(const struct hk_image *image, VkImageAspectFlags aspect)
{
   const struct vk_format_ycbcr_info *ycbcr =
      vk_format_get_ycbcr_info(image->vk.format);
   if (!ycbcr)
      return image->vk.format;

   const uint8_t plane = hk_image_aspects_to_plane(image, aspect);
   if (plane >= ycbcr->n_planes)
      return VK_FORMAT_UNDEFINED;
   return ycbcr->planes[plane].format;
}

static VkFormat
hk_g17p_copy_buffer_to_image_region_format(const struct hk_image *image,
                                           VkImageAspectFlags aspect)
{
   VkFormat plane_vk_format = hk_g17p_copy_plane_format(image, aspect);
   /* Match hk_meta_copy_get_image_properties(): D32/D16 uploads use a raw
    * R32_UINT/R16_UINT color view, not a depth fragment output. Query the
    * format the graphics copy actually renders, preserving every bit. */
   if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
      /* The depth plane of a split depth/stencil image. */
      plane_vk_format = hk_depth_stencil_plane_format(plane_vk_format, 0);
      if (plane_vk_format == VK_FORMAT_D32_SFLOAT)
         plane_vk_format = VK_FORMAT_R32_UINT;
      else if (plane_vk_format == VK_FORMAT_D16_UNORM)
         plane_vk_format = VK_FORMAT_R16_UINT;
   } else if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
      /* Likewise the stencil plane renders through its raw R8_UINT view. */
      plane_vk_format = VK_FORMAT_R8_UINT;
   }
   return plane_vk_format;
}

/* Generic vk_meta_copy_buffer_to_image emits global loads whose align_mul is
 * 1 << (ffs(block_B) - 1); check whether bufferOffset meets that alignment. */
static bool
hk_g17p_copy_buffer_to_image_region_aligned(VkFormat plane_vk_format,
                                            VkDeviceSize buffer_offset)
{
   if (plane_vk_format == VK_FORMAT_UNDEFINED)
      return false;
   const uint32_t plane_block_B = vk_format_get_blocksize(plane_vk_format);
   const uint32_t load_align_B = plane_block_B & (0u - plane_block_B);
   return load_align_B && (buffer_offset % load_align_B) == 0;
}

static bool
hk_g17p_copy_buffer_to_image_has_unaligned_region(
   const struct hk_image *image, const VkCopyBufferToImageInfo2 *info)
{
   for (uint32_t i = 0; i < info->regionCount; ++i) {
      const VkBufferImageCopy2 *region = &info->pRegions[i];
      const VkFormat plane_vk_format =
         hk_g17p_copy_buffer_to_image_region_format(
            image, region->imageSubresource.aspectMask);
      if (plane_vk_format != VK_FORMAT_UNDEFINED &&
          !hk_g17p_copy_buffer_to_image_region_aligned(plane_vk_format,
                                                       region->bufferOffset))
         return true;
   }
   return false;
}

static bool
hk_g17p_copy_buffer_to_image_supported(
   struct hk_device *dev, const struct hk_image *image,
   const VkCopyBufferToImageInfo2 *info)
{
   for (unsigned i = 0; i < info->regionCount; ++i) {
      const VkBufferImageCopy2 *region = &info->pRegions[i];
      /* The gate needs colour-attachment support, which is what
       * hk_get_format_features() reports from ail_pixel_format[].renderable.
       * For a multi-planar destination the core selects the plane format and
       * this is the aspect's own plane; ask about that one. */
      const VkFormat plane_vk_format =
         hk_g17p_copy_buffer_to_image_region_format(
            image, region->imageSubresource.aspectMask);
      const enum pipe_format plane_pipe =
         hk_format_to_pipe_format(plane_vk_format);
      const bool plane_renderable =
         plane_pipe != PIPE_FORMAT_NONE &&
         ail_pixel_format[plane_pipe].renderable;
      if (!hk_g17p_copy_buffer_to_image_region_aligned(plane_vk_format,
                                                       region->bufferOffset))
         return false;
      if (!hk_g17p_buffer_to_image_copy_supported(
      &(const struct hk_g17p_buffer_to_image_copy){
         .chip = dev->dev.chip,
         .format = image->vk.format,
         .plane_format_renderable = plane_renderable,
         .layout = info->dstImageLayout,
         .image_type = image->vk.image_type,
         .samples = image->vk.samples,
         .plane_count = image->plane_count,
         .mip_levels = image->vk.mip_levels,
         .array_layers = image->vk.array_layers,
         .image_extent = image->vk.extent,
         .aspect = region->imageSubresource.aspectMask,
         .mip_level = region->imageSubresource.mipLevel,
         .base_array_layer = region->imageSubresource.baseArrayLayer,
         .layer_count = region->imageSubresource.layerCount,
         .image_offset = region->imageOffset,
         .copy_extent = region->imageExtent,
         .buffer_row_length = region->bufferRowLength,
         .buffer_image_height = region->bufferImageHeight,
      }))
         return false;
   }
   return true;
}

static bool
hk_g17p_block_copy_format(struct hk_device *dev, VkFormat format)
{
   if (!dev || !agx_chip_agx3_path(dev->dev.chip))
      return false;

   switch (hk_g17p_block_format_family(format)) {
   case HK_G17P_BLOCK_FORMAT_BC:
   case HK_G17P_BLOCK_FORMAT_ETC2_EAC:
   case HK_G17P_BLOCK_FORMAT_ASTC_LDR:
   case HK_G17P_BLOCK_FORMAT_ASTC_HDR:
      return true;
   default:
      return false;
   }
}

static struct hk_g17p_buffer_to_image_copy
hk_g17p_buffer_upload_desc(struct hk_device *dev, const struct hk_image *image,
                           const VkCopyBufferToImageInfo2 *info,
                           const VkBufferImageCopy2 *region, uint8_t plane,
                           VkFormat format)
{
   const struct ail_layout *layout = &image->planes[plane].layout;
   return (struct hk_g17p_buffer_to_image_copy){
      .chip = dev->dev.chip,
      /* The raw compute path writes the image with a compute kernel, so it
       * needs no EOT-capable format at all; it reuses the shared gate only for
       * that gate's dimension, layer and mip checks, and the gate insists on a
       * renderable format for the graphics fallback's sake.  Pass it as true
       * here so the rest of those checks still run.  This is also why
       * single-plane 4:2:2 uploads have to come through this path at all: no
       * subsampled pipe format has an ail_pixel_format[] entry, so none of them
       * is renderable, and the graphics path refuses the copy outright with
       * VK_ERROR_FEATURE_NOT_PRESENT. */
      .plane_format_renderable = true,
      .format = format,
      .layout = info->dstImageLayout,
      .image_type = image->vk.image_type,
      .samples = image->vk.samples,
      .plane_count = 1,
      .mip_levels = image->vk.mip_levels,
      .array_layers = image->vk.array_layers,
      .image_extent = {layout->width_px, layout->height_px,
                       image->vk.extent.depth},
      .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
      .mip_level = region->imageSubresource.mipLevel,
      .base_array_layer = region->imageSubresource.baseArrayLayer,
      .layer_count = region->imageSubresource.layerCount,
      .image_offset = region->imageOffset,
      .copy_extent = region->imageExtent,
      .buffer_row_length = region->bufferRowLength,
      .buffer_image_height = region->bufferImageHeight,
   };
}

static bool
hk_g17p_buffer_upload_plane(const struct hk_image *image,
                            VkImageAspectFlags aspect, uint8_t *plane,
                            VkFormat *format)
{
   if (aspect == VK_IMAGE_ASPECT_COLOR_BIT) {
      if (image->plane_count != 1)
         return false;
   } else if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
      if (!vk_format_has_depth(image->vk.format))
         return false;
   } else if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
      if (!vk_format_has_stencil(image->vk.format))
         return false;
   } else if (aspect == VK_IMAGE_ASPECT_PLANE_0_BIT ||
              aspect == VK_IMAGE_ASPECT_PLANE_1_BIT ||
              aspect == VK_IMAGE_ASPECT_PLANE_2_BIT) {
      const struct vk_format_ycbcr_info *ycbcr =
         vk_format_get_ycbcr_info(image->vk.format);
      if (!ycbcr || ycbcr->n_planes <= 1 ||
          hk_image_aspects_to_plane(image, aspect) >= ycbcr->n_planes)
         return false;
   } else {
      return false;
   }

   *plane = hk_image_aspects_to_plane(image, aspect);
   *format = aspect_format(image->vk.format, aspect);
   return *plane < image->plane_count && *format != VK_FORMAT_UNDEFINED;
}

static bool
hk_g17p_padded_rgb_layout(const struct hk_image *image, uint8_t plane,
                          VkFormat format, uint32_t *api_block_B,
                          uint32_t *physical_block_B)
{
   const enum pipe_format api = hk_format_to_pipe_format(format);
   const enum pipe_format physical = hk_padded_image_format(api);
   if (api == PIPE_FORMAT_NONE || physical == api ||
       image->planes[plane].layout.format != physical)
      return false;

   *api_block_B = util_format_get_blocksize(api);
   *physical_block_B = util_format_get_blocksize(physical);
   return *api_block_B != 0 && *physical_block_B != 0 &&
          *api_block_B * 4 == *physical_block_B * 3;
}

/* The M1/M2 path stores three-component formats in four-component tiled
 * images.  Buffer transfers still use the packed Vulkan representation, so
 * the GPU copy needs independent source and destination element sizes. */
struct hk_block_copy_key {
   enum hk_meta_object_key_type type;
   uint32_t block_B;
   uint32_t packed_rgb_buffer_B;
   bool to_image;
   int32_t src_tile_log2_w, src_tile_log2_h;
   int32_t dst_tile_log2_w, dst_tile_log2_h;
};

struct hk_block_copy_push {
   uint64_t src, dst;
   uint32_t src_stride, dst_stride;
   uint32_t src_x, src_y, dst_x, dst_y;
   uint32_t width, height;
};

#define block_push(b, field)                                                   \
   nir_load_push_constant(                                                     \
      b, 1, sizeof(((struct hk_block_copy_push *)0)->field) * 8,               \
      nir_imm_int(b, offsetof(struct hk_block_copy_push, field)))

static nir_def *
hk_block_copy_index(nir_builder *b, nir_def *x, nir_def *y, nir_def *stride,
                    int tile_log2_w, int tile_log2_h)
{
   if (tile_log2_w < 0)
      return nir_iadd(b, nir_umul_2x32_64(b, y, stride), nir_u2u64(b, x));

   nir_def *tile =
      nir_iadd(b, nir_imul(b, nir_ushr_imm(b, y, tile_log2_h), stride),
               nir_ushr_imm(b, x, tile_log2_w));
   nir_def *index = nir_ishl_imm(b, tile, tile_log2_w + tile_log2_h);
   for (unsigned bit = 0; bit < tile_log2_w; bit++)
      index =
         nir_ior(b, index, nir_ishl_imm(b, nir_iand_imm(b, x, 1u << bit), bit));
   for (unsigned bit = 0; bit < tile_log2_h; bit++)
      index = nir_ior(b, index,
                      nir_ishl_imm(b, nir_iand_imm(b, y, 1u << bit), bit + 1));
   return nir_u2u64(b, index);
}

static nir_shader *
hk_build_block_copy(const struct hk_block_copy_key *key)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "hk-meta-block-copy");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *id = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, id, 0);
   nir_def *y = nir_channel(&b, id, 1);
   nir_push_if(&b, nir_iand(&b, nir_ult(&b, x, block_push(&b, width)),
                            nir_ult(&b, y, block_push(&b, height))));

   nir_def *src_el = hk_block_copy_index(
      &b, nir_iadd(&b, x, block_push(&b, src_x)),
      nir_iadd(&b, y, block_push(&b, src_y)), block_push(&b, src_stride),
      key->src_tile_log2_w, key->src_tile_log2_h);
   nir_def *dst_el = hk_block_copy_index(
      &b, nir_iadd(&b, x, block_push(&b, dst_x)),
      nir_iadd(&b, y, block_push(&b, dst_y)), block_push(&b, dst_stride),
      key->dst_tile_log2_w, key->dst_tile_log2_h);

   const unsigned src_B = key->to_image ? key->packed_rgb_buffer_B
                                        : key->block_B;
   const unsigned dst_B = key->to_image ? key->block_B
                                        : key->packed_rgb_buffer_B;
   nir_def *src =
      nir_iadd(&b, block_push(&b, src), nir_imul_imm(&b, src_el, src_B));
   nir_def *dst =
      nir_iadd(&b, block_push(&b, dst), nir_imul_imm(&b, dst_el, dst_B));

   const unsigned bits = (key->packed_rgb_buffer_B / 3) * 8;
   const unsigned component_B = bits / 8;
   /* Apple's G17P compiler witnesses the packed transfer as three explicit
    * component loads and stores.  Preserve that access contract instead of
    * relying on a three-vector global operation in the AGX3 backend. */
   for (unsigned c = 0; c < 3; ++c) {
      nir_def *value = nir_load_global(
         &b, 1, bits, nir_iadd_imm(&b, src, c * component_B),
         .align_mul = component_B);
      nir_store_global(&b, value,
                       nir_iadd_imm(&b, dst, c * component_B),
                       .align_mul = component_B);
   }
   nir_pop_if(&b, NULL);
   return b.shader;
}

#undef block_push

struct hk_block_copy_cache {
   bool valid;
   struct hk_block_copy_key key;
   VkPipelineLayout layout;
   VkPipeline pipeline;
};

static void
hk_dispatch_block_copy(struct hk_cmd_buffer *cmd,
                       const struct hk_block_copy_key *key,
                       const struct hk_block_copy_push *push,
                       struct hk_block_copy_cache *cache)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkCommandBuffer cb = vk_command_buffer_to_handle(&cmd->vk);

   VkPipelineLayout layout;
   VkPipeline pipeline;
   if (cache && cache->valid && memcmp(&cache->key, key, sizeof(*key)) == 0) {
      layout = cache->layout;
      pipeline = cache->pipeline;
   } else {
      const VkPushConstantRange range = {
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .size = sizeof(*push),
      };
      VkResult result =
         vk_meta_get_pipeline_layout(&dev->vk, &dev->meta, NULL, &range,
                                     &key->type, sizeof(key->type), &layout);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return;
      }

      pipeline = vk_meta_lookup_pipeline(&dev->meta, key, sizeof(*key));
      if (pipeline == VK_NULL_HANDLE) {
         const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
            .nir = hk_build_block_copy(key),
         };
         const VkComputePipelineCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage =
               {
                  .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .pNext = &nir_info,
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                  .pName = "main",
               },
            .layout = layout,
         };
         result = vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &info,
                                                  key, sizeof(*key), &pipeline);
         ralloc_free(nir_info.nir);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }
      }

      disp->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
      if (cache) {
         cache->key = *key;
         cache->layout = layout;
         cache->pipeline = pipeline;
         cache->valid = true;
      }
   }

   disp->CmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                          sizeof(*push), push);
   disp->CmdDispatch(cb, DIV_ROUND_UP(push->width, 8),
                     DIV_ROUND_UP(push->height, 8), 1);
}

static int
hk_block_copy_tile_log2(const struct ail_layout *layout, unsigned level,
                        bool height)
{
   if (layout->tiling == AIL_TILING_LINEAR)
      return -1;

   const struct ail_tile tile = layout->tilesize_el[level];
   return util_logbase2(height ? tile.height_el : tile.width_el);
}

static uint32_t
hk_block_copy_stride(const struct ail_layout *layout, unsigned level)
{
   if (layout->tiling == AIL_TILING_LINEAR)
      return ail_get_linear_stride_B(layout, level) /
             ail_get_blocksize_B(layout);

   return DIV_ROUND_UP(layout->stride_el[level],
                       layout->tilesize_el[level].width_el);
}

static bool
hk_g17p_copy_padded_rgb_buffer_image(
   struct hk_cmd_buffer *cmd, struct hk_image *image, VkBuffer buffer_handle,
   uint32_t region_count, const VkBufferImageCopy2 *regions,
   VkImageLayout image_layout, bool to_image)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!agx_chip_agx3_path(dev->dev.chip) ||
       region_count == 0 ||
       image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       (image_layout != (to_image ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                                  : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) &&
        image_layout != VK_IMAGE_LAYOUT_GENERAL))
      return false;

   VK_FROM_HANDLE(hk_buffer, buffer, buffer_handle);
   struct hk_block_copy_cache block_cache = {0};
   for (unsigned r = 0; r < region_count; ++r) {
      const VkBufferImageCopy2 *region = &regions[r];
      uint8_t plane;
      VkFormat format;
      if (!hk_g17p_buffer_upload_plane(
             image, region->imageSubresource.aspectMask, &plane, &format))
         return false;

      const struct ail_layout *layout = &image->planes[plane].layout;
      uint32_t buffer_block_B, block_B;
      if (!hk_g17p_padded_rgb_layout(image, plane, format, &buffer_block_B,
                                     &block_B) ||
          (layout->tiling != AIL_TILING_GPU &&
           layout->tiling != AIL_TILING_LINEAR) ||
          layout->compressed)
         return false;

      const uint32_t block_w = util_format_get_blockwidth(layout->format);
      const uint32_t block_h = util_format_get_blockheight(layout->format);
      const uint32_t level = region->imageSubresource.mipLevel;
      if (level >= image->vk.mip_levels)
         return false;

      const bool is_3d = image->vk.image_type == VK_IMAGE_TYPE_3D;
      const uint32_t layers = vk_image_subresource_layer_count(
         &image->vk, &region->imageSubresource);
      const uint32_t mip_w = u_minify(layout->width_px, level);
      const uint32_t mip_h = u_minify(layout->height_px, level);
      const uint32_t mip_d = u_minify(image->vk.extent.depth, level);
      const uint32_t z = region->imageOffset.z;
      const uint32_t depth = region->imageExtent.depth;
      const uint32_t slices = is_3d ? depth : layers;
      const uint32_t base_slice =
         is_3d ? z : region->imageSubresource.baseArrayLayer;
      const uint32_t x = region->imageOffset.x;
      const uint32_t y = region->imageOffset.y;
      const uint32_t width = region->imageExtent.width;
      const uint32_t height = region->imageExtent.height;
      const uint32_t row_px =
         region->bufferRowLength ? region->bufferRowLength : width;
      const uint32_t image_h_px =
         region->bufferImageHeight ? region->bufferImageHeight : height;

      if (layers == 0 ||
          region->imageSubresource.baseArrayLayer >= image->vk.array_layers ||
          layers > image->vk.array_layers -
                      region->imageSubresource.baseArrayLayer ||
          region->imageOffset.x < 0 || region->imageOffset.y < 0 ||
          region->imageOffset.z < 0 || !depth ||
          (is_3d ? (region->imageSubresource.baseArrayLayer != 0 ||
                    layers != 1 || z >= mip_d || depth > mip_d - z)
                 : (z != 0 || depth != 1)) ||
          (image->vk.image_type == VK_IMAGE_TYPE_1D &&
           (y != 0 || height != 1)) ||
          !width || !height || x >= mip_w || y >= mip_h ||
          width > mip_w - x || height > mip_h - y || (x % block_w) ||
          (y % block_h) ||
          ((width % block_w) && x + width != mip_w) ||
          ((height % block_h) && y + height != mip_h) || row_px < width ||
          image_h_px < height ||
          (region->bufferOffset % (buffer_block_B / 3)))
         return false;

      const uint32_t blocks_x =
         util_format_get_nblocksx(layout->format, width);
      const uint32_t blocks_y =
         util_format_get_nblocksy(layout->format, height);
      const uint64_t buffer_row_B =
         (uint64_t)util_format_get_nblocksx(layout->format, row_px) *
         buffer_block_B;
      const uint64_t buffer_layer_B =
         (uint64_t)util_format_get_nblocksy(layout->format, image_h_px) *
         buffer_row_B;
      /* The dispatch below walks blocks_x x blocks_y blocks per slice at
       * buffer_base + slice * buffer_layer_B with row stride buffer_row_B,
       * so the last byte it touches is:
       *
       *   (slices - 1) layer strides
       * + (blocks_y - 1) row strides
       * + blocks_x blocks of the final row
       *
       * Keeping that inside the buffer or address range is the
       * application's job, as on every other copy path. Refusing here would
       * only defer VK_ERROR_FEATURE_NOT_PRESENT to vkEndCommandBuffer.
       */
      if (!slices)
         return false;
      const uint64_t copied_B = (uint64_t)(slices - 1) * buffer_layer_B +
                                (uint64_t)(blocks_y - 1) * buffer_row_B +
                                (uint64_t)blocks_x * buffer_block_B;

      const uint64_t buffer_base =
         to_image ? hk_buffer_address_ro(buffer, region->bufferOffset)
                  : hk_buffer_address_rw(buffer, region->bufferOffset);
      const uint64_t image_base = hk_image_base_address(image, plane);
      struct hk_block_copy_key key = {
         .type = HK_META_OBJECT_KEY_BLOCK_COPY,
         .block_B = block_B,
         .packed_rgb_buffer_B = buffer_block_B,
         .to_image = to_image,
         .src_tile_log2_w = -1,
         .src_tile_log2_h = -1,
         .dst_tile_log2_w = hk_block_copy_tile_log2(layout, level, false),
         .dst_tile_log2_h = hk_block_copy_tile_log2(layout, level, true),
      };
      if (!to_image) {
         key.src_tile_log2_w = key.dst_tile_log2_w;
         key.src_tile_log2_h = key.dst_tile_log2_h;
         key.dst_tile_log2_w = key.dst_tile_log2_h = -1;
      }

      const uint64_t att_dst = to_image ? image_base : buffer_base;
      /* Declare the range the dispatch actually touches. Whole padded
       * layers would now run past the end of a tightly-sized buffer. */
      const uint64_t att_size = to_image ? layout->size_B : copied_B;
      for (uint32_t slice = 0; slice < slices; ++slice) {
         struct hk_block_copy_push push = {
            .src = buffer_base + slice * buffer_layer_B,
            .dst = image_base +
                   ail_get_layer_level_B(layout, base_slice + slice, level),
            .src_stride = buffer_row_B / buffer_block_B,
            .dst_stride = hk_block_copy_stride(layout, level),
            .dst_x = x / block_w,
            .dst_y = y / block_h,
            .width = blocks_x,
            .height = blocks_y,
         };
         if (!to_image) {
            uint64_t address = push.src;
            push.src = push.dst;
            push.dst = address;
            uint32_t stride = push.src_stride;
            push.src_stride = push.dst_stride;
            push.dst_stride = stride;
            push.src_x = push.dst_x;
            push.src_y = push.dst_y;
            push.dst_x = push.dst_y = 0;
         }

         hk_meta_reserve_compute_attachment(cmd, att_dst, att_size);
         hk_dispatch_block_copy(cmd, &key, &push, &block_cache);
         if (vk_command_buffer_has_error(&cmd->vk))
            return true;
         hk_meta_record_compute_attachment(cmd, att_dst, att_size);
      }
   }

   return true;
}

/* G17P uploads into a plain GPU-tiled image walk the destination in memory
 * (Morton) order instead of libagx_copy_image's row-major byte loop. Each
 * workgroup of 64 covers one run of 64 * elements_per_thread consecutive
 * elements of one tile, so every store instruction of a SIMD group writes 32
 * adjacent elements, whole 128-byte lines from 4-byte elements up, and each
 * element moves as a single load and store of its full size. On the A18 Pro
 * this cuts a 4096x4096 RGBA8 upload by about 35 %, close to a plain
 * buffer-to-buffer copy of the same size. Tiles that are neither square nor
 * twice as wide as tall, or smaller than 64 elements, keep libagx_copy_image.
 */
#define HK_G17P_TILED_UPLOAD_ELEMENTS_PER_THREAD 4

struct hk_g17p_tiled_upload_key {
   uint32_t object;
   uint32_t block_B;
   uint32_t elements_per_thread;
};

struct hk_g17p_tiled_upload_push {
   uint64_t src, dst;
   uint32_t src_pitch_B;
   uint32_t x0, y0, width, height;
   uint32_t tiles_per_row;
   uint32_t tile_x0, tile_y0;
   uint32_t tile_w_log2, tile_h_log2;
};
static_assert(sizeof(struct hk_g17p_tiled_upload_push) == 56,
              "packed push data");

#define tiled_upload_push(b, field)                                            \
   nir_load_push_constant(                                                     \
      b, 1, sizeof(((struct hk_g17p_tiled_upload_push *)0)->field) * 8,        \
      nir_imm_int(b, offsetof(struct hk_g17p_tiled_upload_push, field)))

/* The even bits of the low 16 bits of v, packed. */
static nir_def *
hk_g17p_compact_even16(nir_builder *b, nir_def *v)
{
   v = nir_iand_imm(b, v, 0x5555);
   v = nir_iand_imm(b, nir_ior(b, v, nir_ushr_imm(b, v, 1)), 0x3333);
   v = nir_iand_imm(b, nir_ior(b, v, nir_ushr_imm(b, v, 2)), 0x0f0f);
   return nir_iand_imm(b, nir_ior(b, v, nir_ushr_imm(b, v, 4)), 0x00ff);
}

static nir_shader *
hk_g17p_build_tiled_upload(const struct hk_g17p_tiled_upload_key *key)
{
   nir_builder build = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "hk-meta-g17p-tiled-upload");
   nir_builder *b = &build;
   b->shader->info.workgroup_size[0] = 64;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;

   const unsigned bits = MIN2(key->block_B, 4) * 8;
   const unsigned comps = MAX2(key->block_B / 4, 1);

   nir_def *lid = nir_channel(b, nir_load_local_invocation_id(b), 0);
   nir_def *wg = nir_load_workgroup_id(b);
   nir_def *twl = tiled_upload_push(b, tile_w_log2);
   nir_def *thl = tiled_upload_push(b, tile_h_log2);
   nir_def *tile_x =
      nir_iadd(b, tiled_upload_push(b, tile_x0), nir_channel(b, wg, 1));
   nir_def *tile_y =
      nir_iadd(b, tiled_upload_push(b, tile_y0), nir_channel(b, wg, 2));
   nir_def *area_log2 = nir_iadd(b, twl, thl);
   nir_def *tile_area = nir_ishl(b, nir_imm_int(b, 1), area_log2);
   nir_def *tile_el = nir_ishl(
      b,
      nir_iadd(b, nir_imul(b, tile_y, tiled_upload_push(b, tiles_per_row)),
               tile_x),
      area_log2);
   nir_def *origin_x = nir_ishl(b, tile_x, twl);
   nir_def *origin_y = nir_ishl(b, tile_y, thl);
   /* Morton order: X in the even bits, Y in the odd bits. */
   nir_def *lane_x = hk_g17p_compact_even16(b, lid);
   nir_def *lane_y = hk_g17p_compact_even16(b, nir_ushr_imm(b, lid, 1));
   nir_def *x0 = tiled_upload_push(b, x0), *y0 = tiled_upload_push(b, y0);
   nir_def *width = tiled_upload_push(b, width);
   nir_def *height = tiled_upload_push(b, height);
   nir_def *pitch = tiled_upload_push(b, src_pitch_B);
   nir_def *src = tiled_upload_push(b, src), *dst = tiled_upload_push(b, dst);

   for (unsigned j = 0; j < key->elements_per_thread; ++j) {
      /* The index of this 64-element run within the tile. */
      nir_def *run = nir_iadd_imm(
         b, nir_imul_imm(b, nir_channel(b, wg, 0), key->elements_per_thread),
         j);
      nir_def *m = nir_ior(b, nir_ishl_imm(b, run, 6), lid);
      nir_def *x = nir_ior(
         b, origin_x,
         nir_ior(b, nir_ishl_imm(b, hk_g17p_compact_even16(b, run), 3),
                 lane_x));
      nir_def *y = nir_ior(
         b, origin_y,
         nir_ior(b,
                 nir_ishl_imm(b, hk_g17p_compact_even16(
                                    b, nir_ushr_imm(b, run, 1)), 3),
                 lane_y));
      nir_def *rx = nir_isub(b, x, x0), *ry = nir_isub(b, y, y0);
      nir_push_if(b, nir_iand(b, nir_ult(b, m, tile_area),
                              nir_iand(b, nir_ult(b, rx, width),
                                       nir_ult(b, ry, height))));
      nir_def *src_off = nir_iadd(b, nir_imul(b, ry, pitch),
                                  nir_imul_imm(b, rx, key->block_B));
      nir_def *data =
         nir_load_global(b, comps, bits, nir_iadd(b, src, nir_u2u64(b, src_off)),
                         .align_mul = key->block_B,
                         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      nir_def *dst_off =
         nir_imul_imm(b, nir_iadd(b, tile_el, m), key->block_B);
      nir_store_global(b, data, nir_iadd(b, dst, nir_u2u64(b, dst_off)),
                       .align_mul = key->block_B);
      nir_pop_if(b, NULL);
   }

   return b->shader;
}

/* Whether this upload takes hk_g17p_tiled_upload(), and its shape.
 * Operates in raw element/block coordinates so both uncompressed formats and
 * block-compressed (8B/16B) formats share the same Morton-order upload kernel. */
static bool
hk_g17p_tiled_upload_shape_raw(const struct hk_device *dev, bool dest_tiled,
                               const struct hk_g17p_tile_address_config *tile,
                               uint32_t block_size_B, uint32_t base_x_el,
                               uint32_t base_y_el, uint32_t width_el,
                               uint32_t height_el, uint64_t buffer_row_stride_B,
                               uint64_t src_align, uint64_t dst_align,
                               struct hk_g17p_tiled_upload_key *key,
                               uint32_t groups[3])
{
   if (!agx_chip_agx3_path(dev->dev.chip) || !dest_tiled || !width_el ||
       !height_el)
      return false;

   if (!util_is_power_of_two_nonzero(block_size_B) || block_size_B > 16)
      return false;

   /* The shader emits naturally aligned global loads and stores of block_size_B. */
   if ((src_align | dst_align | buffer_row_stride_B) & (block_size_B - 1))
      return false;

   /* Morton order is dense only for square tiles or tiles twice as wide,
    * up to 128x128 elements (compact_even16 covers 16-bit offsets). Small
    * mip tiles (area_log2 < 6, e.g. 4x4..8x4 blocks) mask inactive lanes via
    * m < tile_area. */
   const uint32_t twl = tile->tile_width_log2, thl = tile->tile_height_log2;
   const uint32_t area_log2 = twl + thl;
   if ((twl != thl && twl != thl + 1) || twl > 7 || thl > 7)
      return false;

   const uint32_t per_thread =
      area_log2 >= 6
         ? MIN2(HK_G17P_TILED_UPLOAD_ELEMENTS_PER_THREAD, 1u << (area_log2 - 6))
         : 1u;
   const uint32_t tx0 = base_x_el >> twl;
   const uint32_t ty0 = base_y_el >> thl;
   const uint64_t x1 = (uint64_t)base_x_el + width_el - 1;
   const uint64_t y1 = (uint64_t)base_y_el + height_el - 1;
   const struct vk_physical_device *pdev = dev->vk.physical;
   groups[0] =
      area_log2 >= 6 ? (1u << (area_log2 - 6 - util_logbase2(per_thread))) : 1u;
   groups[1] = (x1 >> twl) - tx0 + 1;
   groups[2] = (y1 >> thl) - ty0 + 1;
   for (unsigned i = 0; i < 3; ++i) {
      if (groups[i] > pdev->properties.maxComputeWorkGroupCount[i])
         return false;
   }

   /* The shader addresses source and destination with 32-bit offsets. */
   const uint64_t src_span = (uint64_t)(height_el - 1) * buffer_row_stride_B +
                             (uint64_t)width_el * block_size_B;
   const uint64_t dst_end =
      (((uint64_t)(y1 >> thl) * tile->tiles_per_row + (x1 >> twl) + 1)
       << area_log2) * block_size_B;
   if (src_span > UINT32_MAX || dst_end > UINT32_MAX ||
       buffer_row_stride_B > UINT32_MAX)
      return false;

   *key = (struct hk_g17p_tiled_upload_key){
      .object = HK_META_OBJECT_KEY_G17P_TILED_UPLOAD,
      .block_B = block_size_B,
      .elements_per_thread = per_thread,
   };
   return true;
}

static bool
hk_g17p_tiled_upload_shape(const struct hk_device *dev, bool dest_tiled,
                           const struct hk_g17p_tile_address_config *tile,
                           const struct hk_g17p_uncompressed_copy_plan *plan,
                           uint64_t src_align, uint64_t dst_align,
                           struct hk_g17p_tiled_upload_key *key,
                           uint32_t groups[3])
{
   return hk_g17p_tiled_upload_shape_raw(
      dev, dest_tiled, tile, plan->block_size_B, plan->base_x_el,
      plan->base_y_el, plan->width_el, plan->height_el,
      plan->buffer_row_stride_B, src_align, dst_align, key, groups);
}

static void
hk_g17p_tiled_upload(struct hk_cmd_buffer *cmd,
                     const struct hk_g17p_tiled_upload_key *key,
                     const uint32_t groups[3],
                     const struct hk_g17p_tiled_upload_push *push)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(*push),
   };
   VkPipelineLayout layout;
   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, NULL, &push_range, key, sizeof(*key), &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   VkPipeline pipeline = vk_meta_lookup_pipeline(&dev->meta, key, sizeof(*key));
   if (pipeline == VK_NULL_HANDLE) {
      const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
         .nir = hk_g17p_build_tiled_upload(key),
      };
      const VkComputePipelineCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = &nir_info,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .pName = "main",
         },
         .layout = layout,
      };
      result = vk_meta_create_compute_pipeline(
         &dev->vk, &dev->meta, &info, key, sizeof(*key), &pipeline);
      ralloc_free(nir_info.nir);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return;
      }
   }

   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkCommandBuffer cb = vk_command_buffer_to_handle(&cmd->vk);
   disp->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   disp->CmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                          sizeof(*push), push);
   const bool was_meta_overlap = cmd->state.meta_overlap;
   const bool was_global_store = cmd->state.xfer_global_store_recording;
   cmd->state.meta_overlap = true;
   cmd->state.xfer_global_store_recording = true;
   disp->CmdDispatch(cb, groups[0], groups[1], groups[2]);
   cmd->state.xfer_global_store_recording = was_global_store;
   cmd->state.meta_overlap = was_meta_overlap;
   if (cmd->current_cs.cs && cmd->current_cs.cs->has_unflushed_xfer_write) {
      cmd->current_cs.cs->has_unflushed_tiled_upload = true;
      cmd->current_cs.cs->has_unflushed_xfer_buffer_only = false;
      cmd->current_cs.cs->pending_opt_img_alias_flush = true;
   }
}

static_assert(sizeof(struct hk_tiled_upload_region) == 64,
              "keep batched tiled-upload entry cache-line sized");
static_assert(offsetof(struct hk_tiled_upload_region, src) == 0 &&
                 offsetof(struct hk_tiled_upload_region, dst) == 8 &&
                 offsetof(struct hk_tiled_upload_region, src_pitch_B) == 16 &&
                 offsetof(struct hk_tiled_upload_region, x0) == 20 &&
                 offsetof(struct hk_tiled_upload_region, y0) == 24 &&
                 offsetof(struct hk_tiled_upload_region, width) == 28 &&
                 offsetof(struct hk_tiled_upload_region, height) == 32 &&
                 offsetof(struct hk_tiled_upload_region, tiles_per_row) == 36 &&
                 offsetof(struct hk_tiled_upload_region, tile_x0) == 40 &&
                 offsetof(struct hk_tiled_upload_region, tile_y0) == 44 &&
                 offsetof(struct hk_tiled_upload_region, tile_cfg) == 48 &&
                 offsetof(struct hk_tiled_upload_region, wg_start) == 52 &&
                 offsetof(struct hk_tiled_upload_region, tiles_x) == 56 &&
                 offsetof(struct hk_tiled_upload_region, tiles_x_rcp) == 60,
              "vectorized 4x uvec4 layout must match hk_tiled_upload_region");
static_assert((HK_TILED_UPLOAD_BATCH_REGIONS &
               (HK_TILED_UPLOAD_BATCH_REGIONS - 1)) == 0,
              "binary search requires power-of-two batch table size");
static_assert(HK_G17P_TILED_UPLOAD_ELEMENTS_PER_THREAD == 4,
              "batch shader shifts g0 by 2");

struct hk_g17p_tiled_upload_batch_key {
   enum hk_meta_object_key_type object;
   uint32_t block_B;
   uint32_t search_steps;
};

struct hk_g17p_tiled_upload_batch_push {
   uint64_t regions;
   uint32_t count;
};

static nir_def *
load_tiled_upload_region(nir_builder *b, nir_def *region, unsigned field,
                         unsigned bit_size)
{
   return nir_load_global_constant(b, 1, bit_size,
                                   nir_iadd_imm(b, region, field),
                                   .align_mul = bit_size / 8);
}

static nir_shader *
hk_g17p_build_tiled_upload_batch(
   const struct hk_g17p_tiled_upload_batch_key *key)
{
   nir_builder build = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "hk-meta-g17p-tiled-upload-batch");
   nir_builder *b = &build;
   b->shader->info.workgroup_size[0] = 64;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;

   const unsigned bits = MIN2(key->block_B, 4) * 8;
   const unsigned comps = MAX2(key->block_B / 4, 1);

   nir_def *zero = nir_imm_int(b, 0);
   nir_def *table = nir_load_push_constant(
      b, 1, 64, zero,
      .base = offsetof(struct hk_g17p_tiled_upload_batch_push, regions));
   nir_def *count = nir_load_push_constant(
      b, 1, 32, zero,
      .base = offsetof(struct hk_g17p_tiled_upload_batch_push, count));
   nir_def *wg = nir_channel(b, nir_load_workgroup_id(b), 0);
   nir_def *lid = nir_channel(b, nir_load_local_invocation_id(b), 0);

   /* Loop-free workgroup-uniform binary search over prefix-summed wg_start. */
   nir_def *k = zero;
   nir_def *last = nir_iadd_imm(b, count, -1);
   for (uint32_t step = 1u << (key->search_steps - 1); step; step /= 2) {
      nir_def *next = nir_iadd_imm(b, k, step);
      nir_def *idx = nir_umin(b, next, last);
      nir_def *entry = nir_iadd(
         b, table,
         nir_u2u64(b, nir_ishl_imm(b, idx, 6)));
      nir_def *start = load_tiled_upload_region(
         b, entry, offsetof(struct hk_tiled_upload_region, wg_start), 32);
      k = nir_bcsel(b, nir_iand(b, nir_ult(b, next, count),
                                nir_uge(b, wg, start)),
                    next, k);
   }

   nir_def *entry = nir_iadd(b, table, nir_u2u64(b, nir_ishl_imm(b, k, 6)));
   nir_def *v0 = nir_load_global_constant(b, 4, 32, entry, .align_mul = 16);
   nir_def *v1 = nir_load_global_constant(b, 4, 32, nir_iadd_imm(b, entry, 16),
                                          .align_mul = 16);
   nir_def *v2 = nir_load_global_constant(b, 4, 32, nir_iadd_imm(b, entry, 32),
                                          .align_mul = 16);
   nir_def *v3 = nir_load_global_constant(b, 4, 32, nir_iadd_imm(b, entry, 48),
                                          .align_mul = 16);

   nir_def *src =
      nir_pack_64_2x32_split(b, nir_channel(b, v0, 0), nir_channel(b, v0, 1));
   nir_def *dst =
      nir_pack_64_2x32_split(b, nir_channel(b, v0, 2), nir_channel(b, v0, 3));
   nir_def *pitch = nir_channel(b, v1, 0);
   nir_def *x0 = nir_channel(b, v1, 1);
   nir_def *y0 = nir_channel(b, v1, 2);
   nir_def *width = nir_channel(b, v1, 3);
   nir_def *height = nir_channel(b, v2, 0);
   nir_def *tiles_per_row = nir_channel(b, v2, 1);
   nir_def *tile_x0 = nir_channel(b, v2, 2);
   nir_def *tile_y0 = nir_channel(b, v2, 3);
   nir_def *tile_cfg = nir_channel(b, v3, 0);
   nir_def *wg_start = nir_channel(b, v3, 1);
   nir_def *tiles_x = nir_channel(b, v3, 2);
   nir_def *tiles_x_rcp = nir_channel(b, v3, 3);

   nir_def *twl = nir_iand_imm(b, tile_cfg, 0xff);
   nir_def *thl = nir_iand_imm(b, nir_ushr_imm(b, tile_cfg, 8), 0xff);
   nir_def *gx_log2 = nir_ushr_imm(b, tile_cfg, 16);
   nir_def *area_log2 = nir_iadd(b, twl, thl);
   nir_def *tile_area = nir_ishl(b, nir_imm_int(b, 1), area_log2);

   nir_def *wg_local = nir_isub(b, wg, wg_start);
   nir_def *gx_mask =
      nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), gx_log2), -1);
   nir_def *g0 = nir_iand(b, wg_local, gx_mask);
   nir_def *tile_lin = nir_ushr(b, wg_local, gx_log2);
   /* Exact 16-bit udiv tile_lin / tiles_x without software udiv lowering. */
   nir_def *ty_off = nir_bcsel(b, nir_ieq_imm(b, tiles_x_rcp, 0), tile_lin,
                               nir_umul_high(b, tile_lin, tiles_x_rcp));
   nir_def *tx_off = nir_isub(b, tile_lin, nir_imul(b, ty_off, tiles_x));
   nir_def *tile_x = nir_iadd(b, tile_x0, tx_off);
   nir_def *tile_y = nir_iadd(b, tile_y0, ty_off);
   nir_def *tile_el = nir_ishl(
      b, nir_iadd(b, nir_imul(b, tile_y, tiles_per_row), tile_x), area_log2);
   nir_def *origin_x = nir_ishl(b, tile_x, twl);
   nir_def *origin_y = nir_ishl(b, tile_y, thl);

   nir_def *lane_x = hk_g17p_compact_even16(b, lid);
   nir_def *lane_y = hk_g17p_compact_even16(b, nir_ushr_imm(b, lid, 1));

   for (unsigned j = 0; j < HK_G17P_TILED_UPLOAD_ELEMENTS_PER_THREAD; ++j) {
      nir_def *run = nir_iadd_imm(b, nir_ishl_imm(b, g0, 2), j);
      nir_def *m = nir_ior(b, nir_ishl_imm(b, run, 6), lid);
      nir_def *x = nir_ior(
         b, origin_x,
         nir_ior(b, nir_ishl_imm(b, hk_g17p_compact_even16(b, run), 3),
                 lane_x));
      nir_def *y = nir_ior(
         b, origin_y,
         nir_ior(b,
                 nir_ishl_imm(b, hk_g17p_compact_even16(
                                    b, nir_ushr_imm(b, run, 1)), 3),
                 lane_y));
      nir_def *rx = nir_isub(b, x, x0), *ry = nir_isub(b, y, y0);
      nir_push_if(b, nir_iand(b, nir_ult(b, m, tile_area),
                              nir_iand(b, nir_ult(b, rx, width),
                                       nir_ult(b, ry, height))));
      nir_def *src_off = nir_iadd(b, nir_imul(b, ry, pitch),
                                  nir_imul_imm(b, rx, key->block_B));
      nir_def *data =
         nir_load_global(b, comps, bits, nir_iadd(b, src, nir_u2u64(b, src_off)),
                         .align_mul = key->block_B,
                         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      nir_def *dst_off =
         nir_imul_imm(b, nir_iadd(b, tile_el, m), key->block_B);
      nir_store_global(b, data, nir_iadd(b, dst, nir_u2u64(b, dst_off)),
                       .align_mul = key->block_B);
      nir_pop_if(b, NULL);
   }

   return b->shader;
}

static bool
hk_tiled_upload_regions_alloc(struct hk_cmd_buffer *cmd)
{
   if (!cmd->tiled_upload_regions) {
      cmd->tiled_upload_regions =
         malloc(HK_TILED_UPLOAD_BATCH_REGIONS *
                sizeof(struct hk_tiled_upload_region));
   }
   if (!cmd->tiled_upload_attach) {
      cmd->tiled_upload_attach =
         malloc(HK_TILED_UPLOAD_BATCH_REGIONS *
                sizeof(struct hk_tiled_upload_attach));
   }
   return cmd->tiled_upload_regions != NULL && cmd->tiled_upload_attach != NULL;
}

void
hk_tiled_upload_pending_flush(struct hk_cmd_buffer *cmd)
{
   struct hk_tiled_upload_pending pending = cmd->tiled_upload_pending;
   memset(&cmd->tiled_upload_pending, 0, sizeof(cmd->tiled_upload_pending));
   if (!pending.count)
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   hk_sync_xfer_begin_dst_bloom(cmd, pending.dst_valid ? pending.dst_lo : 0,
                                pending.dst_valid ? pending.dst_hi : 0, false,
                                pending.img_bloom);
   const bool was_xfer_upload = cmd->state.xfer_upload_recording;
   const bool was_global_store = cmd->state.xfer_global_store_recording;
   cmd->state.xfer_upload_recording = true;
   cmd->state.xfer_global_store_recording = true;

   /* Save the state inside another meta operation too. Its own vkCmdDispatch()
    * may drain the queue, and still needs the pipeline, push constants and
    * descriptors it has bound. */
   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);

   /* Reserve compute attachments for any uncompressed entries. */
   uint64_t prev_base = 0, prev_size = 0;
   for (uint32_t i = 0; i < pending.count; ++i) {
      const struct hk_tiled_upload_attach *a = &cmd->tiled_upload_attach[i];
      if (a->size_B && (a->base_dst != prev_base || a->size_B != prev_size)) {
         hk_meta_reserve_compute_attachment(cmd, a->base_dst, a->size_B);
         prev_base = a->base_dst;
         prev_size = a->size_B;
      }
   }

   if (pending.count == 1) {
      const struct hk_tiled_upload_region *r = &cmd->tiled_upload_regions[0];
      const uint32_t twl = r->tile_cfg & 0xffu;
      const uint32_t thl = (r->tile_cfg >> 8) & 0xffu;
      const uint32_t area_log2 = twl + thl;
      const uint32_t per_thread =
         area_log2 >= 6 ? MIN2(HK_G17P_TILED_UPLOAD_ELEMENTS_PER_THREAD,
                               1u << (area_log2 - 6))
                        : 1u;
      const uint32_t groups[3] = {
         area_log2 >= 6 ? (1u << (area_log2 - 6 - util_logbase2(per_thread)))
                        : 1u,
         r->tiles_x,
         (((uint64_t)r->y0 + r->height - 1) >> thl) - r->tile_y0 + 1,
      };
      const struct hk_g17p_tiled_upload_key key = {
         .object = HK_META_OBJECT_KEY_G17P_TILED_UPLOAD,
         .block_B = pending.block_B,
         .elements_per_thread = per_thread,
      };
      const struct hk_g17p_tiled_upload_push push = {
         .src = r->src,
         .dst = r->dst,
         .src_pitch_B = r->src_pitch_B,
         .x0 = r->x0,
         .y0 = r->y0,
         .width = r->width,
         .height = r->height,
         .tiles_per_row = r->tiles_per_row,
         .tile_x0 = r->tile_x0,
         .tile_y0 = r->tile_y0,
         .tile_w_log2 = twl,
         .tile_h_log2 = thl,
      };
      hk_g17p_tiled_upload(cmd, &key, groups, &push);
   } else {
      const struct hk_g17p_tiled_upload_batch_key key = {
         .object = HK_META_OBJECT_KEY_G17P_TILED_UPLOAD_BATCH,
         .block_B = pending.block_B,
         .search_steps = pending.count <= 4 ? 2 : (pending.count <= 16 ? 4 : 8),
      };
      const struct hk_g17p_tiled_upload_batch_push push = {
         .regions = hk_pool_upload(
            cmd, cmd->tiled_upload_regions,
            pending.count * sizeof(struct hk_tiled_upload_region), 16),
         .count = pending.count,
      };
      if (unlikely(!push.regions)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      } else {
         const VkPushConstantRange push_range = {
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .size = sizeof(push),
         };
         VkPipelineLayout layout;
         VkResult result = vk_meta_get_pipeline_layout(
            &dev->vk, &dev->meta, NULL, &push_range, &key, sizeof(key), &layout);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&cmd->vk, result);
         } else {
            VkPipeline pipeline =
               vk_meta_lookup_pipeline(&dev->meta, &key, sizeof(key));
            if (pipeline == VK_NULL_HANDLE) {
               const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
                  .sType =
                     VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
                  .nir = hk_g17p_build_tiled_upload_batch(&key),
               };
               const VkComputePipelineCreateInfo info = {
                  .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                  .stage = {
                     .sType =
                        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                     .pNext = &nir_info,
                     .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                     .pName = "main",
                  },
                  .layout = layout,
               };
               result = vk_meta_create_compute_pipeline(
                  &dev->vk, &dev->meta, &info, &key, sizeof(key), &pipeline);
               ralloc_free(nir_info.nir);
               if (result != VK_SUCCESS)
                  vk_command_buffer_set_error(&cmd->vk, result);
            }
            if (result == VK_SUCCESS) {
               const struct vk_device_dispatch_table *disp =
                  &dev->vk.dispatch_table;
               VkCommandBuffer cb = vk_command_buffer_to_handle(&cmd->vk);
               disp->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                     pipeline);
               disp->CmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                      0, sizeof(push), &push);
               const bool was_meta_overlap = cmd->state.meta_overlap;
               cmd->state.meta_overlap = true;
               disp->CmdDispatch(cb, pending.groups, 1, 1);
               cmd->state.meta_overlap = was_meta_overlap;
            }
         }
      }
   }

   prev_base = 0;
   prev_size = 0;
   for (uint32_t i = 0; i < pending.count; ++i) {
      const struct hk_tiled_upload_attach *a = &cmd->tiled_upload_attach[i];
      if (a->size_B && (a->base_dst != prev_base || a->size_B != prev_size)) {
         hk_meta_record_compute_attachment(cmd, a->base_dst, a->size_B);
         prev_base = a->base_dst;
         prev_size = a->size_B;
      }
   }

   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
   cmd->state.xfer_global_store_recording = was_global_store;
   cmd->state.xfer_upload_recording = was_xfer_upload;
   hk_sync_xfer_end(cmd);

   if (cmd->current_cs.cs && cmd->current_cs.cs->has_unflushed_xfer_write) {
      cmd->current_cs.cs->has_unflushed_tiled_upload = true;
      cmd->current_cs.cs->has_unflushed_xfer_buffer_only = false;
      cmd->current_cs.cs->pending_opt_img_alias_flush = true;
   }

   if (pending.crossed_barrier) {
      const VkMemoryBarrier2 barrier = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
         .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .dstStageMask = pending.crossed_dst_stages,
         .dstAccessMask = pending.crossed_dst_access,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &barrier,
      };
      hk_CmdPipelineBarrier2(vk_command_buffer_to_handle(&cmd->vk), &dep);
   }
}

static inline bool
hk_image_plane_has_one_address(const struct hk_image_plane *plane)
{
   return !plane->va && plane->mem && plane->mem->bo &&
          !(plane->mem->bo->flags &
            (AGX_BO_SHARED | AGX_BO_SHAREABLE | AGX_BO_HOST_PTR));
}

static inline bool
hk_tiled_upload_has_one_address(const struct hk_buffer *src_buffer,
                                const struct hk_image *image, uint8_t plane)
{
   return !src_buffer->va && src_buffer->storage_backing_handle &&
          hk_image_plane_has_one_address(&image->planes[plane]);
}

static bool
hk_g17p_tiled_upload_enqueue(
   struct hk_cmd_buffer *cmd, const struct hk_buffer *src_buffer,
   const struct hk_image *image, uint8_t plane, uint32_t block_B,
   const struct hk_g17p_tile_address_config *tile, uint64_t src, uint64_t dst,
   uint32_t src_pitch_B, uint32_t x0, uint32_t y0, uint32_t width,
   uint32_t height, uint64_t attach_base_dst, uint64_t attach_size_B)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   /* Raw stores only ever reach uncompressed destinations; compressed
    * B10G11R11 helpers reuse hk_g17p_copy_uncompressed_buffer_to_image() after
    * decompressing and must fall back to the direct tiled upload dispatch. */
   if (image->planes[plane].layout.compressed)
      return false;
   /* A host query copy capture (hk_qcopy_dst_capture_begin()) sees only the
    * work its CopyBufferToImage records, so dispatch those uploads now. */
   if (!agx_chip_agx3_path(dev->dev.chip) ||
       cmd->state.deferred_clear_count ||
       (dev->host_qcopy_enabled &&
        hk_cmd_track_qcopy_dst_buf(cmd, src_buffer)) ||
       !hk_tiled_upload_regions_alloc(cmd))
      return false;

   const uint32_t twl = tile->tile_width_log2;
   const uint32_t thl = tile->tile_height_log2;
   const uint32_t area_log2 = twl + thl;
   const uint32_t gx_log2 = area_log2 > 8 ? (area_log2 - 8) : 0;
   const uint32_t tx0 = x0 >> twl;
   const uint32_t ty0 = y0 >> thl;
   const uint64_t x1 = (uint64_t)x0 + width - 1;
   const uint64_t y1 = (uint64_t)y0 + height - 1;
   const uint32_t tiles_x = (uint32_t)((x1 >> twl) - tx0 + 1);
   const uint32_t tiles_y = (uint32_t)((y1 >> thl) - ty0 + 1);
   const uint64_t groups64 =
      ((uint64_t)1u << gx_log2) * (uint64_t)tiles_x * (uint64_t)tiles_y;
   if (!groups64 || groups64 > HK_TILED_UPLOAD_BATCH_MAX_GROUPS ||
       tiles_x > 32768u)
      return false;

   const uint32_t entry_groups = (uint32_t)groups64;
   const uint64_t src_span =
      (uint64_t)(height - 1) * src_pitch_B + (uint64_t)width * block_B;
   const uint64_t dst_span =
      (((uint64_t)(y1 >> thl) * tile->tiles_per_row + (x1 >> twl) + 1)
       << area_log2) * block_B;
   if (src_span > UINT32_MAX || dst_span > UINT32_MAX)
      return false;

   const bool single_address =
      hk_tiled_upload_has_one_address(src_buffer, image, plane);
   struct hk_tiled_upload_pending *p = &cmd->tiled_upload_pending;
   bool conflict = false;
   if (p->count) {
      if (p->block_B != block_B ||
          p->count >= HK_TILED_UPLOAD_BATCH_REGIONS ||
          p->groups + entry_groups > HK_TILED_UPLOAD_BATCH_MAX_GROUPS ||
          (p->crossed_barrier && !single_address)) {
         conflict = true;
      } else if ((p->dst_valid &&
                  (hk_ranges_overlap(dst, p->dst_lo, dst_span,
                                     p->dst_hi - p->dst_lo) ||
                   hk_ranges_overlap(src, p->dst_lo, src_span,
                                     p->dst_hi - p->dst_lo))) ||
                 (p->src_valid &&
                  hk_ranges_overlap(dst, p->src_lo, dst_span,
                                    p->src_hi - p->src_lo))) {
         for (uint32_t i = 0; i < p->count; ++i) {
            const struct hk_tiled_upload_region *r =
               &cmd->tiled_upload_regions[i];
            const struct hk_tiled_upload_attach *a =
               &cmd->tiled_upload_attach[i];
            if (hk_ranges_overlap(dst, r->dst, dst_span, a->dst_span_B) ||
                hk_ranges_overlap(src, r->dst, src_span, a->dst_span_B) ||
                hk_ranges_overlap(dst, r->src, dst_span, a->src_span_B)) {
               conflict = true;
               break;
            }
         }
      }
   }
   if (conflict)
      hk_tiled_upload_pending_flush(cmd);

   const uint32_t idx = p->count++;
   const uint32_t tiles_x_rcp =
      tiles_x <= 1u ? 0u : (uint32_t)(((1ull << 32) + tiles_x - 1u) / tiles_x);
   cmd->tiled_upload_regions[idx] = (struct hk_tiled_upload_region){
      .src = src,
      .dst = dst,
      .src_pitch_B = src_pitch_B,
      .x0 = x0,
      .y0 = y0,
      .width = width,
      .height = height,
      .tiles_per_row = tile->tiles_per_row,
      .tile_x0 = tx0,
      .tile_y0 = ty0,
      .tile_cfg = twl | (thl << 8) | (gx_log2 << 16),
      .wg_start = p->groups,
      .tiles_x = tiles_x,
      .tiles_x_rcp = tiles_x_rcp,
   };
   cmd->tiled_upload_attach[idx] = (struct hk_tiled_upload_attach){
      .base_dst = attach_base_dst,
      .size_B = attach_size_B,
      .src_span_B = (uint32_t)src_span,
      .dst_span_B = (uint32_t)dst_span,
   };
   p->single_address_ok =
      idx == 0 ? single_address : (p->single_address_ok && single_address);
   p->groups += entry_groups;
   p->block_B = block_B;
   /* As hk_CmdCopyBufferToImage2() widens the transfer for this upload. */
   p->img_bloom |= hk_image_att_bloom_cmd(cmd, &image->vk) |
                   hk_buffer_xfer_img_bloom(src_buffer);

   uint64_t img_lo = 0, img_hi = 0;
   hk_image_va_range(image, &img_lo, &img_hi);
   if (img_lo < img_hi) {
      img_lo = MIN2(img_lo, dst);
      img_hi = MAX2(img_hi, dst + dst_span);
   } else {
      img_lo = dst;
      img_hi = dst + dst_span;
   }
   if (!p->dst_valid) {
      p->dst_lo = img_lo;
      p->dst_hi = img_hi;
      p->dst_valid = true;
   } else {
      p->dst_lo = MIN2(p->dst_lo, img_lo);
      p->dst_hi = MAX2(p->dst_hi, img_hi);
   }
   if (!p->src_valid) {
      p->src_lo = src;
      p->src_hi = src + src_span;
      p->src_valid = true;
   } else {
      p->src_lo = MIN2(p->src_lo, src);
      p->src_hi = MAX2(p->src_hi, src + src_span);
   }
   return true;
}

static bool
hk_g17p_copy_uncompressed_buffer_to_image_supported(
   struct hk_device *dev, const struct hk_buffer *buffer,
   const struct hk_image *image, const VkCopyBufferToImageInfo2 *info)
{
   if (!agx_chip_agx3_path(dev->dev.chip) || info->regionCount == 0)
      return false;

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkBufferImageCopy2 *region = &info->pRegions[r];
      uint8_t plane;
      VkFormat format;
      if (!hk_g17p_buffer_upload_plane(
             image, region->imageSubresource.aspectMask, &plane, &format))
         return false;

      const struct ail_layout *layout = &image->planes[plane].layout;
      if ((layout->tiling != AIL_TILING_GPU &&
           layout->tiling != AIL_TILING_LINEAR) ||
          layout->compressed ||
          (layout->tiling == AIL_TILING_LINEAR && image->vk.mip_levels != 1))
         return false;

      const struct hk_g17p_buffer_to_image_copy copy =
         hk_g17p_buffer_upload_desc(dev, image, info, region, plane, format);
      struct hk_g17p_uncompressed_copy_plan plan;
      if (!hk_g17p_uncompressed_buffer_to_image_copy_plan(
             &copy, region->bufferOffset, buffer->vk.size, &plan) &&
          !hk_g17p_uncompressed_buffer_to_image_copy_plan_unaligned_compat(
             &copy, region->bufferOffset, buffer->vk.size, &plan))
         return false;
   }

   return true;
}

static void
hk_note_tiled_xfer_write(struct hk_cmd_buffer *cmd)
{
   if (cmd->current_cs.cs && cmd->current_cs.cs->has_unflushed_xfer_write) {
      cmd->current_cs.cs->has_unflushed_tiled_upload = true;
      cmd->current_cs.cs->has_unflushed_xfer_buffer_only = false;
      cmd->current_cs.cs->pending_opt_img_alias_flush = true;
   }
}

static void
hk_dispatch_raw_image_copy(struct hk_cmd_buffer *cmd,
                           struct libagx_copy_image_args args)
{
   if (args.slice_count == 0)
      args.slice_count = 1;

   const uint64_t src_align =
      args.src | (args.slice_count > 1 ? args.src_slice_stride_B : 0);
   const uint64_t dst_align =
      args.dest | (args.slice_count > 1 ? args.dest_slice_stride_B : 0);
   unsigned variant = hk_copy_image_width_variant(
      args.blocksize_B, src_align, args.src_tiled ? 0 : args.src_pitch_B,
      dst_align, args.dest_tiled ? 0 : args.dest_pitch_B);

   /* Transfer regions, mips, and layers without an intervening pipeline
    * barrier are disjoint under Vulkan synchronization rules, so consecutive
    * raw image copies can overlap on AGX3 CDM. */
   const bool was_global_store = cmd->state.xfer_global_store_recording;
   if (cmd->state.xfer_upload_recording)
      cmd->state.xfer_global_store_recording = true;
   libagx_copy_image_struct(
      cmd, agx_3d(args.width_el, args.height_el, args.slice_count),
      AGX_BARRIER_OVERLAP, args, variant);
   cmd->state.xfer_global_store_recording = was_global_store;
   if (args.dest_tiled)
      hk_note_tiled_xfer_write(cmd);
}

static void
hk_g17p_copy_uncompressed_buffer_to_image(
   struct hk_cmd_buffer *cmd, struct hk_buffer *buffer,
   struct hk_image *image, const VkCopyBufferToImageInfo2 *info)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkBufferImageCopy2 *region = &info->pRegions[r];
      uint8_t plane;
      VkFormat format;
      if (!hk_g17p_buffer_upload_plane(
             image, region->imageSubresource.aspectMask, &plane, &format)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }

      const struct ail_layout *layout = &image->planes[plane].layout;
      const uint64_t base_dst = hk_image_base_address(image, plane);
      const bool dest_tiled = layout->tiling == AIL_TILING_GPU;
      const struct hk_g17p_buffer_to_image_copy copy =
         hk_g17p_buffer_upload_desc(dev, image, info, region, plane, format);
      struct hk_g17p_uncompressed_copy_plan plan;
      const bool aligned_plan =
         hk_g17p_uncompressed_buffer_to_image_copy_plan(
            &copy, region->bufferOffset, buffer->vk.size, &plan);
      if (!aligned_plan &&
          !hk_g17p_uncompressed_buffer_to_image_copy_plan_unaligned_compat(
             &copy, region->bufferOffset, buffer->vk.size, &plan)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }

      const uint32_t level = region->imageSubresource.mipLevel;
      struct hk_g17p_tile_address_config tile_config = {0};
      if (dest_tiled) {
         const struct ail_tile tile = layout->tilesize_el[level];
         if (!hk_g17p_tile_address_config_init(
                layout->stride_el[level], tile.width_el, tile.height_el,
                &tile_config)) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
            return;
         }
      }
      const uint64_t base_src =
         hk_buffer_address_ro(buffer, region->bufferOffset);
      const struct libagx_copy_image_args args_template = {
         .width_el = plan.width_el,
         .height_el = plan.height_el,
         .dest_x_el = plan.base_x_el,
         .dest_y_el = plan.base_y_el,
         .dest_pitch_B =
            dest_tiled ? 0 : ail_get_linear_stride_B(layout, level),
         .src_pitch_B = plan.buffer_row_stride_B,
         .dest_tiles_per_row = tile_config.tiles_per_row,
         .dest_tile_width_log2 = tile_config.tile_width_log2,
         .dest_tile_height_log2 = tile_config.tile_height_log2,
         .blocksize_B = plan.block_size_B,
         .dest_tiled = dest_tiled,
         .src_tiled = false,
      };
      const uint64_t dst_slice0 =
         base_dst + ail_get_layer_level_B(layout, plan.first_slice, level);
      const uint64_t src_align =
         base_src | (plan.slice_count > 1 ? plan.buffer_slice_stride_B : 0);
      const uint64_t dst_align =
         dst_slice0 | (plan.slice_count > 1 ? layout->layer_stride_B : 0);
      struct hk_g17p_tiled_upload_key tiled_key;
      uint32_t tiled_groups[3];
      /* Keep the aligned tiled-upload fast path strictly for spec-aligned
       * uploads; spec-invalid unaligned bufferOffset regions bypass it and
       * run through the byte-safe libagx_copy_image fallback below. */
      const bool tiled = aligned_plan &&
         hk_g17p_tiled_upload_shape(
            dev, dest_tiled, &tile_config, &plan, src_align, dst_align,
            &tiled_key, tiled_groups);

      const uint32_t max_groups_z =
         dev->vk.physical->properties.maxComputeWorkGroupCount[2];
      if (!tiled && plan.slice_count > 1 && plan.slice_count <= max_groups_z) {
         hk_tiled_upload_pending_drain(cmd);
         struct libagx_copy_image_args args = args_template;
         args.dest = base_dst +
                     ail_get_layer_level_B(layout, plan.first_slice, level);
         args.src = base_src;
         args.slice_count = plan.slice_count;
         args.dest_slice_stride_B = layout->layer_stride_B;
         args.src_slice_stride_B = plan.buffer_slice_stride_B;
         hk_dispatch_raw_image_copy(cmd, args);
         if (vk_command_buffer_has_error(&cmd->vk))
            return;
         continue;
      }

      for (uint32_t slice = 0; slice < plan.slice_count; ++slice) {
         struct libagx_copy_image_args args = args_template;
         args.dest = base_dst +
                     ail_get_layer_level_B(layout, plan.first_slice + slice,
                                           level);
         args.src = base_src + slice * plan.buffer_slice_stride_B;

         if (tiled) {
            if (hk_g17p_tiled_upload_enqueue(
                   cmd, buffer, image, plane, plan.block_size_B, &tile_config, args.src,
                   args.dest, plan.buffer_row_stride_B, plan.base_x_el,
                   plan.base_y_el, plan.width_el, plan.height_el, base_dst,
                   layout->size_B)) {
               if (vk_command_buffer_has_error(&cmd->vk))
                  return;
               continue;
            }
            hk_tiled_upload_pending_drain(cmd);
            const struct hk_g17p_tiled_upload_push push = {
               .src = args.src,
               .dst = args.dest,
               .src_pitch_B = plan.buffer_row_stride_B,
               .x0 = plan.base_x_el,
               .y0 = plan.base_y_el,
               .width = plan.width_el,
               .height = plan.height_el,
               .tiles_per_row = tile_config.tiles_per_row,
               .tile_x0 = plan.base_x_el >> tile_config.tile_width_log2,
               .tile_y0 = plan.base_y_el >> tile_config.tile_height_log2,
               .tile_w_log2 = tile_config.tile_width_log2,
               .tile_h_log2 = tile_config.tile_height_log2,
            };
            /* Declare the tiled upload's writes per dispatch so a mid-loop
             * compute stream rotation still records the range on every stream. */
            hk_meta_reserve_compute_attachment(cmd, base_dst, layout->size_B);
            hk_g17p_tiled_upload(cmd, &tiled_key, tiled_groups, &push);
            if (vk_command_buffer_has_error(&cmd->vk))
               return;
            hk_meta_record_compute_attachment(cmd, base_dst, layout->size_B);
            continue;
         }

         hk_tiled_upload_pending_drain(cmd);
         /* Upload regions and layers are independent.  The consumer's
          * transfer barrier supplies ordering before mip generation or
          * sampling, so do not serialize the upload batch itself. */
         hk_dispatch_raw_image_copy(cmd, args);
         if (vk_command_buffer_has_error(&cmd->vk))
            return;
      }
   }
}

/*
 * AGX3 Gen10 compute upload into losslessly compressed 2D colour images.
 *
 * Gen10 storage PBE descriptors write compressed 16x16 tiles and maintain
 * compression metadata directly from compute, so linear-buffer uploads execute
 * in one CDM dispatch instead of a graphics render pass.
 *
 * Each 64-thread workgroup covers 32x16 texels aligned to 16x16 compression
 * blocks, assigning one entire 16x16 block to each 32-lane warp in 8x4 Morton
 * order (zero cross-warp contention on compression blocks). For 4-byte formats,
 * full interior workgroups load 128-byte contiguous rows with 16-byte vector
 * global loads through a zero-bank-conflict XOR-swizzled shared tile before
 * issuing Morton-ordered PBE stores.
 */
struct hk_agx3_compressed_buf2img_key {
   enum hk_meta_object_key_type key_type;
   VkFormat view_format;
};

struct hk_agx3_compressed_buf2img_push {
   uint64_t src;
   uint32_t src_pitch_B;
   uint32_t x0;
   uint32_t y0;
   uint32_t width;
   uint32_t height;
   uint32_t tile_x0;
   uint32_t tile_y0;
   uint32_t pad;
};
static_assert(sizeof(struct hk_agx3_compressed_buf2img_push) == 40,
              "AGX3 compressed buf2img push data must be tightly packed");

#define compressed_buf2img_push(b, field)                                      \
   nir_load_push_constant(                                                     \
      b, 1,                                                                    \
      sizeof(((struct hk_agx3_compressed_buf2img_push *)0)->field) * 8,        \
      nir_imm_int(b, offsetof(struct hk_agx3_compressed_buf2img_push, field)))

static nir_def *
hk_agx3_unpack_compressed_buf2img_texel(nir_builder *b, VkFormat view_format,
                                        nir_def *raw, nir_def *zero)
{
   switch (view_format) {
   case VK_FORMAT_R16_UINT:
      return nir_vec4(b, nir_u2u32(b, raw), zero, zero, zero);
   case VK_FORMAT_R8G8B8A8_UINT:
      return nir_vec4(b, nir_iand_imm(b, raw, 0xff),
                      nir_iand_imm(b, nir_ushr_imm(b, raw, 8), 0xff),
                      nir_iand_imm(b, nir_ushr_imm(b, raw, 16), 0xff),
                      nir_ushr_imm(b, raw, 24));
   case VK_FORMAT_R16G16_UINT:
      return nir_vec4(b, nir_iand_imm(b, raw, 0xffff),
                      nir_ushr_imm(b, raw, 16), zero, zero);
   case VK_FORMAT_R32_UINT:
      return nir_vec4(b, raw, zero, zero, zero);
   case VK_FORMAT_R16G16B16A16_UINT: {
      nir_def *w0 = nir_channel(b, raw, 0);
      nir_def *w1 = nir_channel(b, raw, 1);
      return nir_vec4(b, nir_iand_imm(b, w0, 0xffff), nir_ushr_imm(b, w0, 16),
                      nir_iand_imm(b, w1, 0xffff), nir_ushr_imm(b, w1, 16));
   }
   case VK_FORMAT_R32G32_UINT:
      return nir_vec4(b, nir_channel(b, raw, 0), nir_channel(b, raw, 1), zero,
                      zero);
   case VK_FORMAT_R32G32B32A32_UINT:
      return raw;
   default:
      UNREACHABLE("unsupported compressed buf2img view format");
   }
}

static void
hk_agx3_emit_compressed_buf2img_direct(nir_builder *b, nir_variable *dst_img,
                                       VkFormat view_format,
                                       enum pipe_format p_format,
                                       uint32_t block_B, nir_def *src,
                                       nir_def *src_pitch_B, nir_def *x0,
                                       nir_def *y0, nir_def *width,
                                       nir_def *height, nir_def *wg_x0,
                                       nir_def *wg_y0, nir_def *warp_x,
                                       nir_def *mx, nir_def *my, nir_def *zero)
{
   const unsigned bits = MIN2(block_B, 4) * 8;
   const unsigned comps = MAX2(block_B / 4, 1);
   const unsigned align_B = MIN2(block_B, 4);

   for (unsigned t = 0; t < 8; ++t) {
      const unsigned tx = ((t >> 1) & 1u) * 8u;
      const unsigned ty = ((t & 1u) * 4u) + ((t >> 2) * 8u);
      nir_def *lx = nir_iadd_imm(b, nir_iadd(b, warp_x, mx), tx);
      nir_def *ly = nir_iadd_imm(b, my, ty);
      nir_def *px = nir_iadd(b, wg_x0, lx);
      nir_def *py = nir_iadd(b, wg_y0, ly);
      nir_def *rx = nir_isub(b, px, x0);
      nir_def *ry = nir_isub(b, py, y0);

      nir_push_if(b, nir_iand(b, nir_ult(b, rx, width), nir_ult(b, ry, height)));
      {
         nir_def *off =
            nir_iadd(b, nir_imul(b, ry, src_pitch_B),
                     nir_imul_imm(b, rx, block_B));
         nir_def *raw = nir_load_global(
            b, comps, bits, nir_iadd(b, src, nir_u2u64(b, off)),
            .align_mul = align_B,
            .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
         nir_def *val = hk_agx3_unpack_compressed_buf2img_texel(
            b, view_format, raw, zero);
         nir_image_deref_store(
            b, &nir_build_deref_var(b, dst_img)->def,
            nir_vec4(b, px, py, zero, zero), zero, val, zero,
            .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = false,
            .format = p_format, .src_type = nir_type_uint32);
      }
      nir_pop_if(b, NULL);
   }
}

static nir_shader *
build_agx3_compressed_buf2img_shader(
   const struct hk_agx3_compressed_buf2img_key *key)
{
   nir_builder build = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "hk-agx3-compressed-buf2img");
   nir_builder *b = &build;
   b->shader->info.workgroup_size[0] = 64;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;

   const enum pipe_format p_format = hk_format_to_pipe_format(key->view_format);
   const uint32_t block_B = vk_format_get_blocksize(key->view_format);

   nir_variable *dst_img = nir_variable_create(
      b->shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT), "dest");
   dst_img->data.descriptor_set = 0;
   dst_img->data.binding = 0;
   dst_img->data.image.format = p_format;
   dst_img->data.access = ACCESS_NON_READABLE;

   nir_def *lid = nir_channel(b, nir_load_local_invocation_id(b), 0);
   nir_def *wg = nir_load_workgroup_id(b);
   nir_def *src = compressed_buf2img_push(b, src);
   nir_def *src_pitch_B = compressed_buf2img_push(b, src_pitch_B);
   nir_def *x0 = compressed_buf2img_push(b, x0);
   nir_def *y0 = compressed_buf2img_push(b, y0);
   nir_def *width = compressed_buf2img_push(b, width);
   nir_def *height = compressed_buf2img_push(b, height);
   nir_def *wg_x0 =
      nir_iadd(b, compressed_buf2img_push(b, tile_x0),
               nir_ishl_imm(b, nir_channel(b, wg, 0), 5));
   nir_def *wg_y0 =
      nir_iadd(b, compressed_buf2img_push(b, tile_y0),
               nir_ishl_imm(b, nir_channel(b, wg, 1), 4));

   nir_def *warp_x = nir_ishl_imm(b, nir_ushr_imm(b, lid, 5), 4);
   nir_def *lane = nir_iand_imm(b, lid, 31);
   nir_def *mx = hk_nir_compact_bits_8(b, lane);
   nir_def *my = hk_nir_compact_bits_8(b, nir_ushr_imm(b, lane, 1));
   nir_def *zero = nir_imm_int(b, 0);

   if (block_B == 4) {
      nir_variable *tile = nir_variable_create(
         b->shader, nir_var_mem_shared,
         glsl_array_type(glsl_vector_type(GLSL_TYPE_UINT, 4), 128, 0), "tile");
      nir_deref_instr *tile_deref = nir_build_deref_var(b, tile);

      /* Uniform workgroup test: every thread takes the same branch so the
       * shared-memory barrier inside the full-tile fast path is uniform. */
      nir_def *rx0 = nir_isub(b, wg_x0, x0);
      nir_def *ry0 = nir_isub(b, wg_y0, y0);
      nir_def *full_x = nir_iand(b, nir_uge(b, width, rx0),
                                 nir_uge_imm(b, nir_isub(b, width, rx0), 32));
      nir_def *full_y = nir_iand(b, nir_uge(b, height, ry0),
                                 nir_uge_imm(b, nir_isub(b, height, ry0), 16));

      nir_push_if(b, nir_iand(b, full_x, full_y));
      {
         /* Coalesced 128-byte row loads: 8 lanes x 4 texels (16 B) = 32 texels
          * per row, two rows per thread across the 32x16 tile. */
         nir_def *c = nir_iand_imm(b, lid, 7);
         nir_def *r = nir_ushr_imm(b, lid, 3);
         nir_def *off0 =
            nir_iadd(b, nir_imul(b, nir_iadd(b, ry0, r), src_pitch_B),
                     nir_ishl_imm(b, nir_iadd(b, rx0, nir_ishl_imm(b, c, 2)), 2));
         nir_def *off1 = nir_iadd(b, off0, nir_ishl_imm(b, src_pitch_B, 3));
         nir_def *v0 = nir_load_global(
            b, 4, 32, nir_iadd(b, src, nir_u2u64(b, off0)), .align_mul = 4,
            .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
         nir_def *v1 = nir_load_global(
            b, 4, 32, nir_iadd(b, src, nir_u2u64(b, off1)), .align_mul = 4,
            .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

         /* XOR-swizzle vector index by (row & 3) << 1 so both the coalesced
          * vec4 stores and the 8x4 Morton scalar loads are bank-conflict-free. */
         nir_def *swiz_c = nir_ixor(b, c, nir_ishl_imm(b, nir_iand_imm(b, r, 3), 1));
         nir_def *swiz0 = nir_ior(b, nir_ishl_imm(b, r, 3), swiz_c);
         nir_store_deref(b, nir_build_deref_array(b, tile_deref, swiz0), v0,
                         0xf);
         nir_store_deref(
            b, nir_build_deref_array(b, tile_deref, nir_iadd_imm(b, swiz0, 64)),
            v1, 0xf);

         nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);

         nir_def *my_swiz = nir_ishl_imm(b, my, 3);
         nir_def *comp_idx = nir_iand_imm(b, mx, 3);
         for (unsigned t = 0; t < 8; ++t) {
            const unsigned tx = ((t >> 1) & 1u) * 8u;
            const unsigned ty = ((t & 1u) * 4u) + ((t >> 2) * 8u);
            nir_def *lx = nir_iadd_imm(b, nir_iadd(b, warp_x, mx), tx);
            nir_def *ly = nir_iadd_imm(b, my, ty);
            nir_def *swiz_lx = nir_ixor(b, lx, my_swiz);
            nir_def *vec_idx = nir_ior(b, nir_ishl_imm(b, ly, 3),
                                       nir_ushr_imm(b, swiz_lx, 2));
            nir_deref_instr *vec_deref =
               nir_build_deref_array(b, tile_deref, vec_idx);
            nir_def *word = nir_load_deref(
               b, nir_build_deref_array(b, vec_deref, comp_idx));
            nir_def *val = hk_agx3_unpack_compressed_buf2img_texel(
               b, key->view_format, word, zero);
            nir_image_deref_store(
               b, &nir_build_deref_var(b, dst_img)->def,
               nir_vec4(b, nir_iadd(b, wg_x0, lx), nir_iadd(b, wg_y0, ly), zero,
                        zero),
               zero, val, zero, .image_dim = GLSL_SAMPLER_DIM_2D,
               .image_array = false, .format = p_format,
               .src_type = nir_type_uint32);
         }
      }
      nir_push_else(b, NULL);
      {
         hk_agx3_emit_compressed_buf2img_direct(
            b, dst_img, key->view_format, p_format, block_B, src, src_pitch_B,
            x0, y0, width, height, wg_x0, wg_y0, warp_x, mx, my, zero);
      }
      nir_pop_if(b, NULL);
   } else {
      hk_agx3_emit_compressed_buf2img_direct(
         b, dst_img, key->view_format, p_format, block_B, src, src_pitch_B, x0,
         y0, width, height, wg_x0, wg_y0, warp_x, mx, my, zero);
   }

   return b->shader;
}

static VkResult
hk_agx3_compressed_buf2img_pipeline(
   struct hk_device *dev, const struct hk_agx3_compressed_buf2img_key *key,
   VkPipelineLayout *layout_out, VkPipeline *pipeline_out)
{
   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(struct hk_agx3_compressed_buf2img_push),
   };
   static const char layout_key[] = "hk-agx3-compressed-buf2img-layout";

   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, &set_info, &push_range, layout_key,
      sizeof(layout_key), layout_out);
   if (unlikely(result != VK_SUCCESS))
      return result;

   VkPipeline cached = vk_meta_lookup_pipeline(&dev->meta, key, sizeof(*key));
   if (cached != VK_NULL_HANDLE) {
      *pipeline_out = cached;
      return VK_SUCCESS;
   }

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_agx3_compressed_buf2img_shader(key),
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_info,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *layout_out,
   };

   result = vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &info, key,
                                            sizeof(*key), pipeline_out);
   ralloc_free(nir_info.nir);
   return result;
}

static bool
hk_agx3_compressed_buffer_to_image_supported(
   struct hk_device *dev, const struct hk_buffer *buffer,
   const struct hk_image *image, const VkCopyBufferToImageInfo2 *info)
{
   /* Admission follows the Gen10 compressed storage PBE path; an ISA check
    * for AGX3B/C misses AGX3D (G18G), which uses the same Gen10 PBE. */
   const bool dst_is_3d = image->vk.image_type == VK_IMAGE_TYPE_3D;
   if (!hk_agx3_compressed_buf2img_chip_supported(dev->dev.chip) ||
       !hk_chip_supports_compressed_storage_pbe(dev->dev.chip) ||
       info->regionCount == 0 || image->plane_count != 1 ||
       (image->vk.image_type != VK_IMAGE_TYPE_2D &&
        !(dst_is_3d && image->vk.mip_levels == 1)) ||
       image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       image->planes[0].sparse_map ||
       (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) ||
       vk_format_is_depth_or_stencil(image->vk.format) ||
       vk_format_is_block_compressed(image->vk.format) ||
       vk_format_get_blockwidth(image->vk.format) != 1 ||
       vk_format_get_blockheight(image->vk.format) != 1)
      return false;

   const struct ail_layout *layout = &image->planes[0].layout;
   if (layout->tiling != AIL_TILING_GPU || !layout->compressed)
      return false;

   const uint64_t dst_base = hk_image_base_address(image, 0);
   if (!dst_base || (dst_base & 0x3fu) != 0 ||
       ((dst_base + layout->metadata_offset_B) & 0xfu) != 0)
      return false;

   const VkFormat view_format = hk_meta_compressed_copy_format(image->vk.format);
   if (!hk_agx3_compressed_buf2img_view_format_supported(view_format))
      return false;

   const struct vk_physical_device *pdev = dev->vk.physical;
   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkBufferImageCopy2 *region = &info->pRegions[r];
      if (region->imageSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT)
         return false;

      const struct hk_g17p_buffer_to_image_copy copy =
         hk_g17p_buffer_upload_desc(dev, image, info, region, 0,
                                    image->vk.format);
      struct hk_g17p_uncompressed_copy_plan plan;
      if (!hk_g17p_uncompressed_buffer_to_image_copy_plan(
             &copy, region->bufferOffset, buffer->vk.size, &plan))
         return false;

      if (!plan.slice_count || plan.buffer_row_stride_B > UINT32_MAX)
         return false;

      const uint64_t slice_bytes =
         (uint64_t)(plan.height_el - 1u) * plan.buffer_row_stride_B +
         (uint64_t)plan.width_el * plan.block_size_B;
      if (slice_bytes > UINT32_MAX)
         return false;

      if ((plan.first_slice > 0 || plan.slice_count > 1) &&
          (!layout->layer_stride_B || (layout->layer_stride_B & 0x3fu) != 0 ||
           !layout->compression_layer_stride_B ||
           (layout->compression_layer_stride_B & 0xfu) != 0))
         return false;

      struct hk_agx3_compressed_buf2img_grid grid;
      if (!hk_agx3_compressed_buf2img_grid_init(
             plan.base_x_el, plan.base_y_el, plan.width_el, plan.height_el,
             pdev->properties.maxComputeWorkGroupCount[0],
             pdev->properties.maxComputeWorkGroupCount[1], &grid))
         return false;
   }

   return true;
}

static void
hk_agx3_compressed_buffer_to_image(struct hk_cmd_buffer *cmd,
                                   struct hk_buffer *buffer,
                                   struct hk_image *image,
                                   const VkCopyBufferToImageInfo2 *info)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   const struct vk_physical_device *pdev = dev->vk.physical;
   VkCommandBuffer handle = vk_command_buffer_to_handle(&cmd->vk);
   const VkFormat view_format = hk_meta_compressed_copy_format(image->vk.format);
   const struct hk_agx3_compressed_buf2img_key key = {
      .key_type = HK_META_OBJECT_KEY_AGX3_COMPRESSED_BUF2IMG,
      .view_format = view_format,
   };

   VkPipelineLayout layout;
   VkPipeline pipeline;
   VkResult result =
      hk_agx3_compressed_buf2img_pipeline(dev, &key, &layout, &pipeline);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   disp->CmdBindPipeline(handle, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

   VkImageView dst_view = VK_NULL_HANDLE;
   uint32_t bound_level = UINT32_MAX;
   uint32_t bound_layer = UINT32_MAX;
   struct hk_agx3_compressed_buf2img_rect batch_rects[64];
   uint32_t batch_count = 0;

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkBufferImageCopy2 *region = &info->pRegions[r];
      const uint32_t level = region->imageSubresource.mipLevel;
      const struct hk_g17p_buffer_to_image_copy copy =
         hk_g17p_buffer_upload_desc(dev, image, info, region, 0,
                                    image->vk.format);
      struct hk_g17p_uncompressed_copy_plan plan;
      ASSERTED const bool planned =
         hk_g17p_uncompressed_buffer_to_image_copy_plan(
            &copy, region->bufferOffset, buffer->vk.size, &plan);
      assert(planned);

      struct hk_agx3_compressed_buf2img_grid grid;
      ASSERTED const bool gridded = hk_agx3_compressed_buf2img_grid_init(
         plan.base_x_el, plan.base_y_el, plan.width_el, plan.height_el,
         pdev->properties.maxComputeWorkGroupCount[0],
         pdev->properties.maxComputeWorkGroupCount[1], &grid);
      assert(gridded);

      for (uint32_t s = 0; s < plan.slice_count; ++s) {
         const uint32_t slice = plan.first_slice + s;
         const struct hk_agx3_compressed_buf2img_rect cur_rect = {
            .level = level,
            .layer = slice,
            .tile_x0 = grid.tile_x0,
            .tile_y0 = grid.tile_y0,
            .groups_x = grid.groups_x,
            .groups_y = grid.groups_y,
         };
         if (hk_agx3_compressed_buf2img_needs_barrier(
                batch_rects, batch_count, ARRAY_SIZE(batch_rects), &cur_rect)) {
            const VkMemoryBarrier2 barrier = {
               .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
               .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
               .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
               .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
               .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            };
            const VkDependencyInfo dep = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .memoryBarrierCount = 1,
               .pMemoryBarriers = &barrier,
            };
            disp->CmdPipelineBarrier2(handle, &dep);
            batch_count = 0;
         }
         batch_rects[batch_count++] = cur_rect;

         if (level != bound_level || slice != bound_layer) {
            const VkImageViewUsageCreateInfo dst_view_usage = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
               .usage = VK_IMAGE_USAGE_STORAGE_BIT,
            };
            const VkImageViewCreateInfo dst_view_info = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
               .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
               .pNext = &dst_view_usage,
               .image = hk_image_to_handle(image),
               .viewType = VK_IMAGE_VIEW_TYPE_2D,
               .format = view_format,
               .subresourceRange = {
                  .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                  .baseMipLevel = level,
                  .levelCount = 1,
                  .baseArrayLayer = slice,
                  .layerCount = 1,
               },
            };
            result = vk_meta_create_image_view(&cmd->vk, &dev->meta,
                                               &dst_view_info, &dst_view);
            if (unlikely(result != VK_SUCCESS)) {
               vk_command_buffer_set_error(&cmd->vk, result);
               return;
            }

            const VkDescriptorImageInfo dst_info = {
               .imageLayout = info->dstImageLayout,
               .imageView = dst_view,
            };
            const VkWriteDescriptorSet write = {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstBinding = 0,
               .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
               .descriptorCount = 1,
               .pImageInfo = &dst_info,
            };
            disp->CmdPushDescriptorSetKHR(handle,
                                          VK_PIPELINE_BIND_POINT_COMPUTE,
                                          layout, 0, 1, &write);
            bound_level = level;
            bound_layer = slice;
         }

         const struct hk_agx3_compressed_buf2img_push push = {
            .src = hk_buffer_address_ro(
               buffer,
               region->bufferOffset + (uint64_t)s * plan.buffer_slice_stride_B),
            .src_pitch_B = (uint32_t)plan.buffer_row_stride_B,
            .x0 = plan.base_x_el,
            .y0 = plan.base_y_el,
            .width = plan.width_el,
            .height = plan.height_el,
            .tile_x0 = grid.tile_x0,
            .tile_y0 = grid.tile_y0,
         };
         disp->CmdPushConstants(handle, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                sizeof(push), &push);
         hk_meta_reserve_compute_attachment(
            cmd, hk_image_base_address(image, 0),
            image->planes[0].layout.size_B);
         disp->CmdDispatch(handle, grid.groups_x, grid.groups_y, 1);
         hk_meta_record_compute_attachment(cmd, hk_image_base_address(image, 0),
                                           image->planes[0].layout.size_B);
      }
   }
}

static struct hk_g17p_buffer_to_image_copy
hk_g17p_compressed_copy_desc(const struct hk_device *dev,
                             const struct hk_image *image,
                             VkImageLayout layout,
                             const VkBufferImageCopy2 *region)
{
   return (struct hk_g17p_buffer_to_image_copy){
      .chip = dev->dev.chip,
      .format = image->vk.format,
      .layout = layout,
      .image_type = image->vk.image_type,
      .samples = image->vk.samples,
      .plane_count = image->plane_count,
      .mip_levels = image->vk.mip_levels,
      .array_layers = image->vk.array_layers,
      .image_extent = image->vk.extent,
      .aspect = region->imageSubresource.aspectMask,
      .mip_level = region->imageSubresource.mipLevel,
      .base_array_layer = region->imageSubresource.baseArrayLayer,
      .layer_count = region->imageSubresource.layerCount,
      .image_offset = region->imageOffset,
      .copy_extent = region->imageExtent,
      .buffer_row_length = region->bufferRowLength,
      .buffer_image_height = region->bufferImageHeight,
   };
}

static bool
hk_g17p_copy_compressed_buffer_to_image(
   struct hk_cmd_buffer *cmd, struct hk_image *image,
   const VkCopyBufferToImageInfo2 *info)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!hk_g17p_block_copy_format(dev, image->vk.format) ||
       image->plane_count != 1 ||
       image->planes[0].layout.tiling != AIL_TILING_GPU ||
       !hk_g17p_transfer_dst_layout_supported(info->dstImageLayout))
      return false;

   VK_FROM_HANDLE(hk_buffer, buffer, info->srcBuffer);

   /* Validate all regions before emitting commands so an invalid or
    * out-of-bounds region fails closed without partial dispatches. */
   for (unsigned r = 0; r < info->regionCount; ++r) {
      const VkBufferImageCopy2 *region = &info->pRegions[r];
      const struct hk_g17p_buffer_to_image_copy copy =
         hk_g17p_compressed_copy_desc(dev, image, info->dstImageLayout, region);
      struct hk_g17p_compressed_copy_plan plan;
      if (!hk_g17p_compressed_buffer_to_image_copy_plan(
             &copy, region->bufferOffset, buffer->vk.size, &plan) &&
          !hk_g17p_compressed_buffer_to_image_copy_plan_unaligned_compat(
             &copy, region->bufferOffset, buffer->vk.size, &plan))
         return false;
   }

   for (unsigned r = 0; r < info->regionCount; ++r) {
      const VkBufferImageCopy2 *region = &info->pRegions[r];
      const uint32_t level = region->imageSubresource.mipLevel;
      const struct hk_g17p_buffer_to_image_copy copy =
         hk_g17p_compressed_copy_desc(dev, image, info->dstImageLayout, region);
      struct hk_g17p_compressed_copy_plan plan;
      const bool aligned_plan = hk_g17p_compressed_buffer_to_image_copy_plan(
         &copy, region->bufferOffset, buffer->vk.size, &plan);
      if (!aligned_plan) {
         ASSERTED const bool compat_ok =
            hk_g17p_compressed_buffer_to_image_copy_plan_unaligned_compat(
               &copy, region->bufferOffset, buffer->vk.size, &plan);
         assert(compat_ok);
      }

      const uint64_t base_src =
         hk_buffer_address_ro(buffer, region->bufferOffset);
      const uint64_t base_dst = hk_image_base_address(image, 0);

      const struct ail_layout *layout = &image->planes[0].layout;
      const struct ail_tile tile = layout->tilesize_el[level];
      struct hk_g17p_tile_address_config tile_config;
      if (!hk_g17p_tile_address_config_init(
             layout->stride_el[level], tile.width_el, tile.height_el,
             &tile_config)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
         return true;
      }
      const struct libagx_copy_image_args args_template = {
         .width_el = plan.blocks_x,
         .height_el = plan.blocks_y,
         .dest_x_el = plan.base_x_el,
         .dest_y_el = plan.base_y_el,
         .src_pitch_B = plan.buffer_row_stride_B,
         .dest_tiles_per_row = tile_config.tiles_per_row,
         .dest_tile_width_log2 = tile_config.tile_width_log2,
         .dest_tile_height_log2 = tile_config.tile_height_log2,
         .blocksize_B = plan.block_size_B,
         .dest_tiled = true,
         .src_tiled = false,
      };

      const uint64_t dst_slice0 =
         base_dst + ail_get_layer_level_B(layout, plan.first_slice, level);
      struct hk_g17p_tiled_upload_key tiled_key;
      uint32_t tiled_groups[3];
      /* Fast block-aligned tiled upload path stays untouched for spec-valid
       * regions. Spec-invalid unaligned bufferOffset regions bypass it and
       * fall through to the byte-safe libagx_copy_image kernel below. */
      if (aligned_plan && plan.slice_count == 1 &&
          (plan.block_size_B == 8 || plan.block_size_B == 16) &&
          hk_g17p_tiled_upload_shape_raw(
             dev, true, &tile_config, plan.block_size_B, plan.base_x_el,
             plan.base_y_el, plan.blocks_x, plan.blocks_y,
             plan.buffer_row_stride_B, base_src, dst_slice0, &tiled_key,
             tiled_groups)) {
         if (hk_g17p_tiled_upload_enqueue(
                cmd, buffer, image, 0, plan.block_size_B, &tile_config, base_src,
                dst_slice0, plan.buffer_row_stride_B, plan.base_x_el,
                plan.base_y_el, plan.blocks_x, plan.blocks_y, 0, 0)) {
            if (vk_command_buffer_has_error(&cmd->vk))
               return true;
            continue;
         }
         hk_tiled_upload_pending_drain(cmd);
         const struct hk_g17p_tiled_upload_push push = {
            .src = base_src,
            .dst = dst_slice0,
            .src_pitch_B = plan.buffer_row_stride_B,
            .x0 = plan.base_x_el,
            .y0 = plan.base_y_el,
            .width = plan.blocks_x,
            .height = plan.blocks_y,
            .tiles_per_row = tile_config.tiles_per_row,
            .tile_x0 = plan.base_x_el >> tile_config.tile_width_log2,
            .tile_y0 = plan.base_y_el >> tile_config.tile_height_log2,
            .tile_w_log2 = tile_config.tile_width_log2,
            .tile_h_log2 = tile_config.tile_height_log2,
         };
         hk_g17p_tiled_upload(cmd, &tiled_key, tiled_groups, &push);
         if (vk_command_buffer_has_error(&cmd->vk))
            return true;
         continue;
      }

      hk_tiled_upload_pending_drain(cmd);
      const uint32_t max_groups_z =
         dev->vk.physical->properties.maxComputeWorkGroupCount[2];
      if (plan.slice_count > 1 && plan.slice_count <= max_groups_z) {
         struct libagx_copy_image_args args = args_template;
         args.dest = dst_slice0;
         args.src = base_src;
         args.slice_count = plan.slice_count;
         args.dest_slice_stride_B = layout->layer_stride_B;
         args.src_slice_stride_B = plan.buffer_slice_stride_B;
         hk_dispatch_raw_image_copy(cmd, args);
         if (vk_command_buffer_has_error(&cmd->vk))
            return true;
         continue;
      }

      for (uint32_t slice = 0; slice < plan.slice_count; ++slice) {
         const uint32_t dst_slice = plan.first_slice + slice;
         struct libagx_copy_image_args args = args_template;
         args.dest = base_dst + ail_get_layer_level_B(layout, dst_slice, level);
         args.src = base_src + slice * plan.buffer_slice_stride_B;

         /* One precompiled kernel walks the complete rectangle in AIL's
          * Morton order. The former nested loop dispatched a separate generic
          * vk_meta copy for every 8- or 16-byte compressed block, repeatedly
          * rebuilding and uploading the same Ioto program during STK texture
          * loading. Keep the same weak inter-dispatch barrier as that path;
          * slices are independent. */
         hk_dispatch_raw_image_copy(cmd, args);
         if (vk_command_buffer_has_error(&cmd->vk))
            return true;
      }
   }

   return true;
}

static bool
hk_g17p_copy_compressed_image_to_buffer(
   struct hk_cmd_buffer *cmd, struct hk_image *image,
   const VkCopyImageToBufferInfo2 *info)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!hk_g17p_block_copy_format(dev, image->vk.format) ||
       image->plane_count != 1 ||
       image->planes[0].layout.tiling != AIL_TILING_GPU ||
       !hk_g17p_transfer_src_layout_supported(info->srcImageLayout))
      return false;

   VK_FROM_HANDLE(hk_buffer, buffer, info->dstBuffer);

   for (unsigned r = 0; r < info->regionCount; ++r) {
      const VkBufferImageCopy2 *region = &info->pRegions[r];
      const struct hk_g17p_buffer_to_image_copy copy =
         hk_g17p_compressed_copy_desc(dev, image, info->srcImageLayout, region);
      struct hk_g17p_compressed_copy_plan plan;
      if (!hk_g17p_compressed_image_to_buffer_copy_plan(
             &copy, region->bufferOffset, buffer->vk.size, &plan) &&
          !hk_g17p_compressed_image_to_buffer_copy_plan_unaligned_compat(
             &copy, region->bufferOffset, buffer->vk.size, &plan))
         return false;
   }

   for (unsigned r = 0; r < info->regionCount; ++r) {
      const VkBufferImageCopy2 *region = &info->pRegions[r];
      const uint32_t level = region->imageSubresource.mipLevel;
      const struct hk_g17p_buffer_to_image_copy copy =
         hk_g17p_compressed_copy_desc(dev, image, info->srcImageLayout, region);
      struct hk_g17p_compressed_copy_plan plan;
      if (!hk_g17p_compressed_image_to_buffer_copy_plan(
             &copy, region->bufferOffset, buffer->vk.size, &plan)) {
         ASSERTED const bool compat_ok =
            hk_g17p_compressed_image_to_buffer_copy_plan_unaligned_compat(
               &copy, region->bufferOffset, buffer->vk.size, &plan);
         assert(compat_ok);
      }

      const uint64_t base_src = hk_image_base_address(image, 0);
      const uint64_t base_dst =
         hk_buffer_address_rw(buffer, region->bufferOffset);

      const struct ail_layout *layout = &image->planes[0].layout;
      const struct ail_tile tile = layout->tilesize_el[level];
      struct hk_g17p_tile_address_config tile_config;
      if (!hk_g17p_tile_address_config_init(
             layout->stride_el[level], tile.width_el, tile.height_el,
             &tile_config)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
         return true;
      }
      const struct libagx_copy_image_args args_template = {
         .width_el = plan.blocks_x,
         .height_el = plan.blocks_y,
         .src_x_el = plan.base_x_el,
         .src_y_el = plan.base_y_el,
         .dest_pitch_B = plan.buffer_row_stride_B,
         .src_tiles_per_row = tile_config.tiles_per_row,
         .src_tile_width_log2 = tile_config.tile_width_log2,
         .src_tile_height_log2 = tile_config.tile_height_log2,
         .blocksize_B = plan.block_size_B,
         .dest_tiled = false,
         .src_tiled = true,
      };

      const uint32_t max_groups_z =
         dev->vk.physical->properties.maxComputeWorkGroupCount[2];
      if (plan.slice_count > 1 && plan.slice_count <= max_groups_z) {
         struct libagx_copy_image_args args = args_template;
         args.dest = base_dst;
         args.src = base_src +
                    ail_get_layer_level_B(layout, plan.first_slice, level);
         args.slice_count = plan.slice_count;
         args.dest_slice_stride_B = plan.buffer_slice_stride_B;
         args.src_slice_stride_B = layout->layer_stride_B;
         hk_dispatch_raw_image_copy(cmd, args);
         if (vk_command_buffer_has_error(&cmd->vk))
            return true;
         continue;
      }

      for (uint32_t slice = 0; slice < plan.slice_count; ++slice) {
         const uint32_t src_slice = plan.first_slice + slice;
         struct libagx_copy_image_args args = args_template;
         args.dest = base_dst + slice * plan.buffer_slice_stride_B;
         args.src = base_src + ail_get_layer_level_B(layout, src_slice, level);

         hk_dispatch_raw_image_copy(cmd, args);
         if (vk_command_buffer_has_error(&cmd->vk))
            return true;
      }
   }

   return true;
}

/* Bounded app-compatibility fallback for spec-invalid element-unaligned
 * uncompressed image-to-buffer readbacks on AGX3 non-compressed AIL layouts.
 * Spec-valid aligned readbacks return false with *rejected_out = false so the
 * existing aligned hk_meta_copy_image_to_buffer2 path stays untouched. */
static bool
hk_g17p_copy_uncompressed_image_to_buffer_unaligned_compat(
   struct hk_cmd_buffer *cmd, struct hk_image *image,
   const VkCopyImageToBufferInfo2 *info, bool *rejected_out)
{
   *rejected_out = false;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!agx_chip_agx3_path(dev->dev.chip) || info->regionCount == 0)
      return false;

   VK_FROM_HANDLE(hk_buffer, buffer, info->dstBuffer);

   /* Detect any spec-invalid unaligned bufferOffset across all regions before
    * filtering out compressed layouts, non-uploadable aspects (e.g. depth), or
    * unsupported srcImageLayout so unsupported unaligned readbacks fail closed
    * instead of falling through to hk_meta_copy_image_to_buffer2(). */
   bool has_unaligned = false;
   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkBufferImageCopy2 *region = &info->pRegions[r];
      const VkFormat plane_vk_format =
         hk_g17p_copy_buffer_to_image_region_format(
            image, region->imageSubresource.aspectMask);
      if (plane_vk_format == VK_FORMAT_UNDEFINED)
         continue;
      const uint32_t block_B = vk_format_get_blocksize(plane_vk_format);
      if (block_B > 1 && (region->bufferOffset % block_B) != 0) {
         has_unaligned = true;
         break;
      }
   }
   if (!has_unaligned)
      return false;

   if (!hk_g17p_transfer_src_layout_supported(info->srcImageLayout)) {
      *rejected_out = true;
      return false;
   }

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkBufferImageCopy2 *region = &info->pRegions[r];
      uint8_t plane;
      VkFormat format;
      if (!hk_g17p_buffer_upload_plane(
             image, region->imageSubresource.aspectMask, &plane, &format)) {
         *rejected_out = true;
         return false;
      }
      const struct ail_layout *layout = &image->planes[plane].layout;
      if ((layout->tiling != AIL_TILING_GPU &&
           layout->tiling != AIL_TILING_LINEAR) ||
          layout->compressed ||
          (layout->tiling == AIL_TILING_LINEAR && image->vk.mip_levels != 1)) {
         *rejected_out = true;
         return false;
      }
      const struct hk_g17p_buffer_to_image_copy copy = {
         .chip = dev->dev.chip,
         .plane_format_renderable = true,
         .format = format,
         .layout = info->srcImageLayout,
         .image_type = image->vk.image_type,
         .samples = image->vk.samples,
         .plane_count = 1,
         .mip_levels = image->vk.mip_levels,
         .array_layers = image->vk.array_layers,
         .image_extent = {layout->width_px, layout->height_px,
                          image->vk.extent.depth},
         .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
         .mip_level = region->imageSubresource.mipLevel,
         .base_array_layer = region->imageSubresource.baseArrayLayer,
         .layer_count = region->imageSubresource.layerCount,
         .image_offset = region->imageOffset,
         .copy_extent = region->imageExtent,
         .buffer_row_length = region->bufferRowLength,
         .buffer_image_height = region->bufferImageHeight,
      };
      struct hk_g17p_uncompressed_copy_plan plan;
      if (!hk_g17p_uncompressed_image_to_buffer_copy_plan_unaligned_compat(
             &copy, region->bufferOffset, buffer->vk.size, &plan)) {
         *rejected_out = true;
         return false;
      }
   }

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkBufferImageCopy2 *region = &info->pRegions[r];
      uint8_t plane;
      VkFormat format;
      ASSERTED const bool plane_ok = hk_g17p_buffer_upload_plane(
         image, region->imageSubresource.aspectMask, &plane, &format);
      assert(plane_ok);

      const struct ail_layout *layout = &image->planes[plane].layout;
      const uint32_t level = region->imageSubresource.mipLevel;
      const bool src_tiled = layout->tiling == AIL_TILING_GPU;
      const struct hk_g17p_buffer_to_image_copy copy = {
         .chip = dev->dev.chip,
         .plane_format_renderable = true,
         .format = format,
         .layout = info->srcImageLayout,
         .image_type = image->vk.image_type,
         .samples = image->vk.samples,
         .plane_count = 1,
         .mip_levels = image->vk.mip_levels,
         .array_layers = image->vk.array_layers,
         .image_extent = {layout->width_px, layout->height_px,
                          image->vk.extent.depth},
         .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
         .mip_level = level,
         .base_array_layer = region->imageSubresource.baseArrayLayer,
         .layer_count = region->imageSubresource.layerCount,
         .image_offset = region->imageOffset,
         .copy_extent = region->imageExtent,
         .buffer_row_length = region->bufferRowLength,
         .buffer_image_height = region->bufferImageHeight,
      };
      struct hk_g17p_uncompressed_copy_plan plan;
      ASSERTED const bool planned =
         hk_g17p_uncompressed_image_to_buffer_copy_plan_unaligned_compat(
            &copy, region->bufferOffset, buffer->vk.size, &plan);
      assert(planned);

      struct hk_g17p_tile_address_config tile_config = {0};
      if (src_tiled) {
         const struct ail_tile tile = layout->tilesize_el[level];
         if (!hk_g17p_tile_address_config_init(
                layout->stride_el[level], tile.width_el, tile.height_el,
                &tile_config)) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
            return true;
         }
      }

      const uint64_t base_src = hk_image_base_address(image, plane);
      const uint64_t base_dst =
         hk_buffer_address_rw(buffer, region->bufferOffset);
      const struct libagx_copy_image_args args_template = {
         .width_el = plan.width_el,
         .height_el = plan.height_el,
         .src_x_el = plan.base_x_el,
         .src_y_el = plan.base_y_el,
         .dest_pitch_B = plan.buffer_row_stride_B,
         .src_pitch_B =
            src_tiled ? 0 : ail_get_linear_stride_B(layout, level),
         .src_tiles_per_row = tile_config.tiles_per_row,
         .src_tile_width_log2 = tile_config.tile_width_log2,
         .src_tile_height_log2 = tile_config.tile_height_log2,
         .blocksize_B = plan.block_size_B,
         .dest_tiled = false,
         .src_tiled = src_tiled,
      };

      const uint32_t max_groups_z =
         dev->vk.physical->properties.maxComputeWorkGroupCount[2];
      if (plan.slice_count > 1 && plan.slice_count <= max_groups_z) {
         struct libagx_copy_image_args args = args_template;
         args.dest = base_dst;
         args.src = base_src +
                    ail_get_layer_level_B(layout, plan.first_slice, level);
         args.slice_count = plan.slice_count;
         args.dest_slice_stride_B = plan.buffer_slice_stride_B;
         args.src_slice_stride_B = layout->layer_stride_B;
         hk_dispatch_raw_image_copy(cmd, args);
         if (vk_command_buffer_has_error(&cmd->vk))
            return true;
         continue;
      }

      for (uint32_t slice = 0; slice < plan.slice_count; ++slice) {
         const uint32_t src_slice = plan.first_slice + slice;
         struct libagx_copy_image_args args = args_template;
         args.dest = base_dst + slice * plan.buffer_slice_stride_B;
         args.src = base_src + ail_get_layer_level_B(layout, src_slice, level);

         hk_dispatch_raw_image_copy(cmd, args);
         if (vk_command_buffer_has_error(&cmd->vk))
            return true;
      }
   }

   return true;
}

static bool
hk_g17p_raw_image_copy_supported(struct hk_device *dev,
                                 const struct hk_image *src,
                                 const struct hk_image *dst,
                                 const VkCopyImageInfo2 *info)
{
   if (!agx_chip_agx3_path(dev->dev.chip) ||
       info->regionCount == 0 ||
       src->vk.samples != dst->vk.samples ||
       (src->vk.samples != VK_SAMPLE_COUNT_1_BIT &&
        src->vk.samples != VK_SAMPLE_COUNT_2_BIT &&
        src->vk.samples != VK_SAMPLE_COUNT_4_BIT &&
        src->vk.samples != VK_SAMPLE_COUNT_8_BIT) ||
       !hk_g17p_transfer_src_layout_supported(info->srcImageLayout) ||
       !hk_g17p_transfer_dst_layout_supported(info->dstImageLayout))
      return false;

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageCopy2 *region = &info->pRegions[r];
      struct hk_g17p_copy_aspect_plan aspects;
      if (!hk_g17p_copy_aspect_plan(region->srcSubresource.aspectMask,
                                    region->dstSubresource.aspectMask,
                                    &aspects) ||
          region->srcSubresource.mipLevel >= src->vk.mip_levels ||
          region->dstSubresource.mipLevel >= dst->vk.mip_levels)
         return false;

      for (unsigned a = 0; a < aspects.count; ++a) {
         const uint8_t src_plane =
            hk_image_aspects_to_plane(src, aspects.src[a]);
         const uint8_t dst_plane =
            hk_image_aspects_to_plane(dst, aspects.dst[a]);
         if (src_plane >= src->plane_count || dst_plane >= dst->plane_count)
            return false;

         const VkFormat src_format =
            aspect_format(src->vk.format, aspects.src[a]);
         const VkFormat dst_format =
            aspect_format(dst->vk.format, aspects.dst[a]);
         struct hk_g17p_image_copy_element_plan plan;
         if (!hk_g17p_image_copy_element_plan(
                src_format, dst_format, region, &plan))
            return false;

         const struct ail_layout *src_layout =
            &src->planes[src_plane].layout;
         const struct ail_layout *dst_layout =
            &dst->planes[dst_plane].layout;
         uint32_t storage_B;
         if (!hk_g17p_image_copy_storage_block(
                plan.block_size_B, ail_get_blocksize_B(src_layout),
                ail_get_blocksize_B(dst_layout), &storage_B))
            return false;
         const uint64_t raw_block_B = (uint64_t)storage_B * src->vk.samples;
         if (raw_block_B > 128 ||
             (raw_block_B > 16 && (raw_block_B & 15) != 0))
            return false;
         if (src->vk.samples > 1 &&
             (src_layout->tiling != AIL_TILING_GPU ||
              dst_layout->tiling != AIL_TILING_GPU))
            return false;
         if ((src_layout->tiling != AIL_TILING_GPU &&
              src_layout->tiling != AIL_TILING_LINEAR) ||
             (dst_layout->tiling != AIL_TILING_GPU &&
              dst_layout->tiling != AIL_TILING_LINEAR) ||
             src_layout->compressed || dst_layout->compressed)
            return false;

         const uint32_t src_level = region->srcSubresource.mipLevel;
         const uint32_t dst_level = region->dstSubresource.mipLevel;
         if ((src_layout->tiling == AIL_TILING_GPU &&
              src_layout->level_offsets_B[src_level + 1] -
                 src_layout->level_offsets_B[src_level] > UINT32_MAX) ||
             (dst_layout->tiling == AIL_TILING_GPU &&
              dst_layout->level_offsets_B[dst_level + 1] -
                 dst_layout->level_offsets_B[dst_level] > UINT32_MAX))
            return false;
         const struct ail_tile src_tile = src_layout->tilesize_el[src_level];
         const struct ail_tile dst_tile = dst_layout->tilesize_el[dst_level];
         struct hk_g17p_tile_address_config src_tile_config;
         struct hk_g17p_tile_address_config dst_tile_config;
         if ((src_layout->tiling == AIL_TILING_GPU &&
              !hk_g17p_tile_address_config_init(
                 src_layout->stride_el[src_level], src_tile.width_el,
                 src_tile.height_el, &src_tile_config)) ||
             (dst_layout->tiling == AIL_TILING_GPU &&
              !hk_g17p_tile_address_config_init(
                 dst_layout->stride_el[dst_level], dst_tile.width_el,
                 dst_tile.height_el, &dst_tile_config)))
            return false;
      }

      const uint32_t src_slices =
         src->vk.image_type == VK_IMAGE_TYPE_3D
            ? region->extent.depth
            : vk_image_subresource_layer_count(&src->vk,
                                                &region->srcSubresource);
      const uint32_t dst_slices =
         dst->vk.image_type == VK_IMAGE_TYPE_3D
            ? region->extent.depth
            : vk_image_subresource_layer_count(&dst->vk,
                                                &region->dstSubresource);
      VkImageCopy2 last;
      if (!src_slices || !hk_g17p_image_copy_slice(
            dev->dev.chip, src->vk.image_type, dst->vk.image_type,
            src_slices, dst_slices, region, src_slices - 1, &last))
         return false;

   }

   return true;
}

static void
hk_g17p_copy_raw_image(struct hk_cmd_buffer *cmd, struct hk_image *src,
                       struct hk_image *dst, const VkCopyImageInfo2 *info)
{
   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageCopy2 *region = &info->pRegions[r];
      const uint32_t src_level = region->srcSubresource.mipLevel;
      const uint32_t dst_level = region->dstSubresource.mipLevel;
      const uint32_t src_slices =
         src->vk.image_type == VK_IMAGE_TYPE_3D
            ? region->extent.depth
            : vk_image_subresource_layer_count(&src->vk,
                                                &region->srcSubresource);
      const uint32_t dst_slices =
         dst->vk.image_type == VK_IMAGE_TYPE_3D
            ? region->extent.depth
            : vk_image_subresource_layer_count(&dst->vk,
                                                &region->dstSubresource);
      struct hk_g17p_copy_aspect_plan aspects;
      const bool mapped = hk_g17p_copy_aspect_plan(
         region->srcSubresource.aspectMask, region->dstSubresource.aspectMask,
         &aspects);
      assert(mapped);
      for (unsigned a = 0; a < aspects.count; ++a) {
         const uint8_t src_plane =
            hk_image_aspects_to_plane(src, aspects.src[a]);
         const uint8_t dst_plane =
            hk_image_aspects_to_plane(dst, aspects.dst[a]);
         const VkFormat src_format =
            aspect_format(src->vk.format, aspects.src[a]);
         const VkFormat dst_format =
            aspect_format(dst->vk.format, aspects.dst[a]);
         struct hk_g17p_image_copy_element_plan plan;
         const bool planned = hk_g17p_image_copy_element_plan(
            src_format, dst_format, region, &plan);
         assert(planned);

         const struct ail_layout *src_layout =
            &src->planes[src_plane].layout;
         const struct ail_layout *dst_layout =
            &dst->planes[dst_plane].layout;
         /* A raw copy moves storage, not API texels: a three-component image
          * is stored four-component, so the element the tiled addressing
          * indexes is wider than the packed Vulkan block. */
         uint32_t storage_B;
         const bool sized = hk_g17p_image_copy_storage_block(
            plan.block_size_B, ail_get_blocksize_B(src_layout),
            ail_get_blocksize_B(dst_layout), &storage_B);
         assert(sized);
         const uint32_t raw_block_size_B = storage_B * src->vk.samples;
         const struct ail_tile src_tile = src_layout->tilesize_el[src_level];
         const struct ail_tile dst_tile = dst_layout->tilesize_el[dst_level];
         const bool src_tiled = src_layout->tiling == AIL_TILING_GPU;
         const bool dst_tiled = dst_layout->tiling == AIL_TILING_GPU;
         struct hk_g17p_tile_address_config src_tile_config = {0};
         struct hk_g17p_tile_address_config dst_tile_config = {0};
         const bool addressed =
            (!src_tiled || hk_g17p_tile_address_config_init(
                               src_layout->stride_el[src_level],
                               src_tile.width_el, src_tile.height_el,
                               &src_tile_config)) &&
            (!dst_tiled || hk_g17p_tile_address_config_init(
                               dst_layout->stride_el[dst_level],
                               dst_tile.width_el, dst_tile.height_el,
                               &dst_tile_config));
         assert(addressed);

         const struct hk_device *dev = hk_cmd_buffer_device(cmd);
         const uint64_t linear_slice_B =
            (src_level < src_layout->levels && dst_level < dst_layout->levels &&
             src_level + 1 < ARRAY_SIZE(src_layout->level_offsets_B) &&
             dst_level + 1 < ARRAY_SIZE(dst_layout->level_offsets_B))
               ? hk_g17p_linear_tiled_slice_bytes(
                    &(struct hk_g17p_linear_tiled_slice_copy){
                       .src_tiled = src_tiled,
                       .dst_tiled = dst_tiled,
                       .src_compressed = src_layout->compressed,
                       .dst_compressed = dst_layout->compressed,
                       .src_sparse =
                          (src->vk.create_flags &
                           VK_IMAGE_CREATE_SPARSE_BINDING_BIT) != 0,
                       .dst_sparse =
                          (dst->vk.create_flags &
                           VK_IMAGE_CREATE_SPARSE_BINDING_BIT) != 0,
                       .src_type = src->vk.image_type,
                       .dst_type = dst->vk.image_type,
                       .src_samples = src->vk.samples,
                       .dst_samples = dst->vk.samples,
                       .src_w_el = DIV_ROUND_UP(
                          u_minify(src_layout->width_px, src_level),
                          util_format_get_blockwidth(src_layout->format)),
                       .src_h_el = DIV_ROUND_UP(
                          u_minify(src_layout->height_px, src_level),
                          util_format_get_blockheight(src_layout->format)),
                       .dst_w_el = DIV_ROUND_UP(
                          u_minify(dst_layout->width_px, dst_level),
                          util_format_get_blockwidth(dst_layout->format)),
                       .dst_h_el = DIV_ROUND_UP(
                          u_minify(dst_layout->height_px, dst_level),
                          util_format_get_blockheight(dst_layout->format)),
                       .src_tile_w_el = src_tile.width_el,
                       .src_tile_h_el = src_tile.height_el,
                       .dst_tile_w_el = dst_tile.width_el,
                       .dst_tile_h_el = dst_tile.height_el,
                       .src_tiles_per_row = src_tile_config.tiles_per_row,
                       .dst_tiles_per_row = dst_tile_config.tiles_per_row,
                       .raw_block_size_B = raw_block_size_B,
                       .src_level = src_level,
                       .src_levels = src_layout->levels,
                       .dst_level = dst_level,
                       .dst_levels = dst_layout->levels,
                       .src_level_size_B =
                          ail_get_level_size_B(src_layout, src_level),
                       .dst_level_size_B =
                          ail_get_level_size_B(dst_layout, dst_level),
                       .max_groups_x =
                          dev->vk.physical->properties.maxComputeWorkGroupCount[0],
                       .plan = plan,
                    })
               : 0;

         const struct libagx_copy_image_args args_template = {
            .width_el = plan.width_el,
            .height_el = plan.height_el,
            .dest_x_el = plan.dst_x_el,
            .dest_y_el = plan.dst_y_el,
            .src_x_el = plan.src_x_el,
            .src_y_el = plan.src_y_el,
            .dest_pitch_B =
               dst_tiled ? 0 : ail_get_linear_stride_B(dst_layout, dst_level),
            .src_pitch_B =
               src_tiled ? 0 : ail_get_linear_stride_B(src_layout, src_level),
            .dest_tiles_per_row = dst_tile_config.tiles_per_row,
            .src_tiles_per_row = src_tile_config.tiles_per_row,
            .dest_tile_width_log2 = dst_tile_config.tile_width_log2,
            .dest_tile_height_log2 = dst_tile_config.tile_height_log2,
            .src_tile_width_log2 = src_tile_config.tile_width_log2,
            .src_tile_height_log2 = src_tile_config.tile_height_log2,
            .blocksize_B = raw_block_size_B,
            .dest_tiled = dst_tiled,
            .src_tiled = src_tiled,
         };

         const uint32_t max_groups_z =
            dev->vk.physical->properties.maxComputeWorkGroupCount[2];
         if (!linear_slice_B && src_slices > 1 && src_slices <= max_groups_z) {
            const uint32_t src_first_slice =
               src->vk.image_type == VK_IMAGE_TYPE_3D
                  ? (uint32_t)region->srcOffset.z
                  : region->srcSubresource.baseArrayLayer;
            const uint32_t dst_first_slice =
               dst->vk.image_type == VK_IMAGE_TYPE_3D
                  ? (uint32_t)region->dstOffset.z
                  : region->dstSubresource.baseArrayLayer;
            struct libagx_copy_image_args args = args_template;
            args.dest = hk_image_base_address(dst, dst_plane) +
                        ail_get_layer_level_B(dst_layout, dst_first_slice,
                                              dst_level);
            args.src = hk_image_base_address(src, src_plane) +
                       ail_get_layer_level_B(src_layout, src_first_slice,
                                             src_level);
            args.slice_count = src_slices;
            args.dest_slice_stride_B = dst_layout->layer_stride_B;
            args.src_slice_stride_B = src_layout->layer_stride_B;

            hk_dispatch_raw_image_copy(cmd, args);
            if (vk_command_buffer_has_error(&cmd->vk))
               return;
            continue;
         }

         for (uint32_t slice = 0; slice < src_slices; ++slice) {
            VkImageCopy2 one;
            const bool sliced = hk_g17p_image_copy_slice(
               dev->dev.chip, src->vk.image_type, dst->vk.image_type,
               src_slices, dst_slices, region, slice, &one);
            assert(sliced);
            const uint32_t src_slice =
               src->vk.image_type == VK_IMAGE_TYPE_3D
                  ? one.srcOffset.z
                  : one.srcSubresource.baseArrayLayer;
            const uint32_t dst_slice =
               dst->vk.image_type == VK_IMAGE_TYPE_3D
                  ? one.dstOffset.z
                  : one.dstSubresource.baseArrayLayer;
            const uint64_t dst_off =
               ail_get_layer_level_B(dst_layout, dst_slice, dst_level);
            const uint64_t src_off =
               ail_get_layer_level_B(src_layout, src_slice, src_level);
            const uint64_t dst_addr = hk_image_base_address(dst, dst_plane) + dst_off;
            const uint64_t src_addr = hk_image_base_address(src, src_plane) + src_off;
            if (linear_slice_B &&
                hk_g17p_linear_tiled_slice_addrs_valid(
                   dst_addr, dst_off, dst_layout->size_B, src_addr, src_off,
                   src_layout->size_B, linear_slice_B)) {
               const uint32_t uint4s = (uint32_t)(linear_slice_B >> 4);
               libagx_copy_uint4(cmd, agx_1d(agx_copy_uint4_threads_x(uint4s)),
                                 AGX_BARRIER_OVERLAP, dst_addr, src_addr,
                                 uint4s);
               if (vk_command_buffer_has_error(&cmd->vk))
                  return;
               continue;
            }
            struct libagx_copy_image_args args = args_template;
            args.dest = dst_addr;
            args.src = src_addr;

            hk_dispatch_raw_image_copy(cmd, args);
            if (vk_command_buffer_has_error(&cmd->vk))
               return;
         }
      }
   }
}

/*
 * HAL200/AGX3B compute copy from a losslessly compressed colour source image
 * into an uncompressed (GPU-tiled or linear) destination image.
 *
 * Without this path, a compressed-to-uncompressed vkCmdCopyImage2 falls back
 * to one graphics render pass per slice/mip (e.g. cubemap/array copies from a
 * compressed render target into a plain texture or staging image). Here each
 * region reads the compressed source through the texture unit using the
 * canonical UINT view of its AIL compression channel class
 * (ail_is_view_compatible()), repacks the raw channel bits losslessly, and
 * writes directly into the uncompressed destination layout in a single CDM
 * dispatch across slices.
 */
#define HK_G17P_COMP_SRC_COPY_WG_SIZE 16

struct hk_g17p_comp_src_copy_key {
   enum hk_meta_object_key_type key_type;
   uint8_t mode;
   bool src_is_3d;
   bool dst_tiled;
   uint8_t pad;
};
static_assert(sizeof(struct hk_g17p_comp_src_copy_key) == 8,
              "G17P compressed-src copy key must have no implicit padding");

struct hk_g17p_comp_src_copy_push {
   uint64_t dst_addr;
   uint64_t dst_slice_stride_B;
   uint32_t width_el;
   uint32_t height_el;
   uint32_t src_x0;
   uint32_t src_y0;
   uint32_t dst_x0;
   uint32_t dst_y0;
   uint32_t dst_pitch_or_tpr;
   uint32_t dst_tile_w_log2;
   uint32_t dst_tile_h_log2;
   uint32_t src_slice_base;
   uint32_t slice_count;
   uint32_t pad;
};
static_assert(sizeof(struct hk_g17p_comp_src_copy_push) == 64,
              "G17P compressed-src copy push data must be tightly packed");

#define comp_src_copy_push(b, field)                                           \
   nir_load_push_constant(                                                     \
      b, 1, sizeof(((struct hk_g17p_comp_src_copy_push *)0)->field) * 8,       \
      nir_imm_int(b, offsetof(struct hk_g17p_comp_src_copy_push, field)))

static unsigned
hk_g17p_comp_src_copy_mode_block_B(enum hk_g17p_comp_src_copy_mode mode)
{
   switch (mode) {
   case HK_G17P_COMP_SRC_COPY_R8:
      return 1;
   case HK_G17P_COMP_SRC_COPY_R8G8:
   case HK_G17P_COMP_SRC_COPY_R16:
      return 2;
   case HK_G17P_COMP_SRC_COPY_R8G8B8A8:
   case HK_G17P_COMP_SRC_COPY_R16G16:
   case HK_G17P_COMP_SRC_COPY_R32:
   case HK_G17P_COMP_SRC_COPY_R10G10B10A2:
      return 4;
   case HK_G17P_COMP_SRC_COPY_R16G16B16A16:
   case HK_G17P_COMP_SRC_COPY_R32G32:
      return 8;
   case HK_G17P_COMP_SRC_COPY_R32G32B32A32:
      return 16;
   default:
      UNREACHABLE("invalid compressed-src copy mode");
   }
}

static nir_shader *
build_g17p_comp_src_copy_shader(const struct hk_g17p_comp_src_copy_key *key)
{
   nir_builder build = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "hk-g17p-comp-src-copy");
   nir_builder *b = &build;
   b->shader->info.workgroup_size[0] = HK_G17P_COMP_SRC_COPY_WG_SIZE;
   b->shader->info.workgroup_size[1] = HK_G17P_COMP_SRC_COPY_WG_SIZE;
   b->shader->info.workgroup_size[2] = 1;

   const enum glsl_sampler_dim dim =
      key->src_is_3d ? GLSL_SAMPLER_DIM_3D : GLSL_SAMPLER_DIM_2D;
   nir_variable *texture = nir_variable_create(
      b->shader, nir_var_uniform,
      glsl_sampler_type(dim, false, !key->src_is_3d, GLSL_TYPE_UINT), "source");
   texture->data.descriptor_set = 0;
   texture->data.binding = 0;

   nir_def *lid = nir_load_local_invocation_id(b);
   nir_def *wg = nir_load_workgroup_id(b);
   nir_def *lx, *ly;
   if (key->dst_tiled) {
      /* Match the GPU-tiled Morton order inside each 16x16 workgroup so every
       * 32-lane warp writes a contiguous 8x4 tile block. */
      nir_def *inv =
         nir_ior(b, nir_channel(b, lid, 0),
                 nir_ishl_imm(b, nir_channel(b, lid, 1), 4));
      lx = hk_nir_compact_bits_8(b, inv);
      ly = hk_nir_compact_bits_8(b, nir_ushr_imm(b, inv, 1));
   } else {
      lx = nir_channel(b, lid, 0);
      ly = nir_channel(b, lid, 1);
   }

   nir_def *x = nir_ior(b, nir_ishl_imm(b, nir_channel(b, wg, 0), 4), lx);
   nir_def *y = nir_ior(b, nir_ishl_imm(b, nir_channel(b, wg, 1), 4), ly);
   nir_def *z = nir_channel(b, wg, 2);

   nir_if *x_if =
      nir_push_if(b, nir_ult(b, x, comp_src_copy_push(b, width_el)));
   x_if->control = nir_selection_control_dont_flatten;
   nir_if *y_if =
      nir_push_if(b, nir_ult(b, y, comp_src_copy_push(b, height_el)));
   y_if->control = nir_selection_control_dont_flatten;
   {
      nir_def *sx = nir_iadd(b, comp_src_copy_push(b, src_x0), x);
      nir_def *sy = nir_iadd(b, comp_src_copy_push(b, src_y0), y);
      nir_def *sz = key->src_is_3d
                       ? nir_iadd(b, comp_src_copy_push(b, src_slice_base), z)
                       : z;
      nir_def *v = nir_txf(b, nir_vec3(b, sx, sy, sz),
                           .texture_deref = nir_build_deref_var(b, texture));
      nir_def_as_tex(v)->backend_flags = AGX_TEXTURE_FLAG_NO_CLAMP;

      const enum hk_g17p_comp_src_copy_mode mode =
         (enum hk_g17p_comp_src_copy_mode)key->mode;
      const unsigned block_B = hk_g17p_comp_src_copy_mode_block_B(mode);
      const unsigned block_shift = util_logbase2(block_B);

      nir_def *packed = NULL;
      switch (mode) {
      case HK_G17P_COMP_SRC_COPY_R8:
         packed = nir_u2u8(b, nir_channel(b, v, 0));
         break;
      case HK_G17P_COMP_SRC_COPY_R8G8:
         packed = nir_u2u16(
            b, nir_ior(b, nir_iand_imm(b, nir_channel(b, v, 0), 0xff),
                       nir_ishl_imm(
                          b, nir_iand_imm(b, nir_channel(b, v, 1), 0xff), 8)));
         break;
      case HK_G17P_COMP_SRC_COPY_R16:
         packed = nir_u2u16(b, nir_channel(b, v, 0));
         break;
      case HK_G17P_COMP_SRC_COPY_R8G8B8A8:
         packed = nir_ior(
            b,
            nir_ior(b, nir_iand_imm(b, nir_channel(b, v, 0), 0xff),
                    nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 1), 0xff),
                                 8)),
            nir_ior(
               b,
               nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 2), 0xff), 16),
               nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 3), 0xff),
                            24)));
         break;
      case HK_G17P_COMP_SRC_COPY_R16G16:
         packed = nir_ior(
            b, nir_iand_imm(b, nir_channel(b, v, 0), 0xffff),
            nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 1), 0xffff), 16));
         break;
      case HK_G17P_COMP_SRC_COPY_R32:
         packed = nir_channel(b, v, 0);
         break;
      case HK_G17P_COMP_SRC_COPY_R10G10B10A2:
         packed = nir_ior(
            b,
            nir_ior(
               b, nir_iand_imm(b, nir_channel(b, v, 0), 0x3ff),
               nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 1), 0x3ff),
                            10)),
            nir_ior(
               b,
               nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 2), 0x3ff),
                            20),
               nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 3), 0x3),
                            30)));
         break;
      case HK_G17P_COMP_SRC_COPY_R16G16B16A16: {
         nir_def *lo = nir_ior(
            b, nir_iand_imm(b, nir_channel(b, v, 0), 0xffff),
            nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 1), 0xffff), 16));
         nir_def *hi = nir_ior(
            b, nir_iand_imm(b, nir_channel(b, v, 2), 0xffff),
            nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 3), 0xffff), 16));
         packed = nir_vec2(b, lo, hi);
         break;
      }
      case HK_G17P_COMP_SRC_COPY_R32G32:
         packed = nir_vec2(b, nir_channel(b, v, 0), nir_channel(b, v, 1));
         break;
      case HK_G17P_COMP_SRC_COPY_R32G32B32A32:
         packed = v;
         break;
      default:
         UNREACHABLE("invalid compressed-src copy mode");
      }

      nir_def *dx = nir_iadd(b, comp_src_copy_push(b, dst_x0), x);
      nir_def *dy = nir_iadd(b, comp_src_copy_push(b, dst_y0), y);
      nir_def *slice_base = nir_iadd(
         b, comp_src_copy_push(b, dst_addr),
         nir_imul(b, nir_u2u64(b, z),
                  comp_src_copy_push(b, dst_slice_stride_B)));

      nir_def *dst_off;
      if (key->dst_tiled) {
         nir_def *tw = comp_src_copy_push(b, dst_tile_w_log2);
         nir_def *th = comp_src_copy_push(b, dst_tile_h_log2);
         nir_def *tx_mask =
            nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), tw), -1);
         nir_def *ty_mask =
            nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), th), -1);
         nir_def *tile = nir_iadd(
            b,
            nir_imul(b, nir_ushr(b, dy, th),
                     comp_src_copy_push(b, dst_pitch_or_tpr)),
            nir_ushr(b, dx, tw));
         nir_def *morton = nir_ior(
            b, hk_nir_spread_bits(b, nir_iand(b, dx, tx_mask)),
            nir_ishl_imm(b, hk_nir_spread_bits(b, nir_iand(b, dy, ty_mask)),
                         1));
         nir_def *elem = nir_ior(b, nir_ishl(b, tile, nir_iadd(b, tw, th)),
                                 morton);
         dst_off = nir_ishl_imm(b, nir_u2u64(b, elem), block_shift);
      } else {
         dst_off = nir_iadd(
            b, nir_umul_2x32_64(b, dy, comp_src_copy_push(b, dst_pitch_or_tpr)),
            nir_ishl_imm(b, nir_u2u64(b, dx), block_shift));
      }

      nir_store_global(b, packed, nir_iadd(b, slice_base, dst_off),
                       .align_mul = block_B);
   }
   nir_pop_if(b, y_if);
   nir_pop_if(b, x_if);

   return b->shader;
}

#undef comp_src_copy_push

static VkResult
hk_g17p_comp_src_copy_pipeline(struct hk_device *dev,
                               const struct hk_g17p_comp_src_copy_key *key,
                               VkPipelineLayout *layout_out,
                               VkPipeline *pipeline_out)
{
   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(struct hk_g17p_comp_src_copy_push),
   };
   static const char layout_key[] = "hk-g17p-comp-src-copy-layout";

   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, &set_info, &push_range, layout_key,
      sizeof(layout_key), layout_out);
   if (unlikely(result != VK_SUCCESS))
      return result;

   VkPipeline cached = vk_meta_lookup_pipeline(&dev->meta, key, sizeof(*key));
   if (cached != VK_NULL_HANDLE) {
      *pipeline_out = cached;
      return VK_SUCCESS;
   }

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_g17p_comp_src_copy_shader(key),
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_info,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *layout_out,
   };

   result = vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &info, key,
                                            sizeof(*key), pipeline_out);
   ralloc_free(nir_info.nir);
   return result;
}

static bool
hk_g17p_comp_src_copy_supported(const struct hk_device *dev,
                                const struct hk_image *src,
                                const struct hk_image *dst,
                                const VkCopyImageInfo2 *info)
{
   if (!hk_agx3_comp_src_copy_chip_supported(dev->dev.chip) ||
       info->regionCount == 0 ||
       src == dst ||
       src->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       dst->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       src->plane_count != 1 || dst->plane_count != 1 ||
       (src->vk.image_type != VK_IMAGE_TYPE_2D &&
        src->vk.image_type != VK_IMAGE_TYPE_3D) ||
       (dst->vk.image_type != VK_IMAGE_TYPE_1D &&
        dst->vk.image_type != VK_IMAGE_TYPE_2D &&
        dst->vk.image_type != VK_IMAGE_TYPE_3D) ||
       !hk_g17p_transfer_src_layout_supported(info->srcImageLayout) ||
       !hk_g17p_transfer_dst_layout_supported(info->dstImageLayout))
      return false;

   const struct ail_layout *src_layout = &src->planes[0].layout;
   const struct ail_layout *dst_layout = &dst->planes[0].layout;
   if (!src_layout->compressed || dst_layout->compressed ||
       src_layout->tiling != AIL_TILING_GPU ||
       (dst_layout->tiling != AIL_TILING_GPU &&
        dst_layout->tiling != AIL_TILING_LINEAR))
      return false;

   const uint64_t src_base = hk_image_base_address(src, 0);
   const uint64_t dst_base = hk_image_base_address(dst, 0);
   if (hk_g17p_va_ranges_overlap(src_base, src_layout->size_B,
                                 dst_base, dst_layout->size_B))
      return false;

   enum hk_g17p_comp_src_copy_mode mode;
   VkFormat view_fmt;
   uint32_t src_block_B;
   if (!hk_g17p_comp_src_copy_format(src->vk.format, &mode, &view_fmt,
                                     &src_block_B) ||
       !ail_is_view_compatible(src_layout, hk_format_to_pipe_format(view_fmt)) ||
       ail_get_blocksize_B(src_layout) != src_block_B)
      return false;

   if (dst_layout->tiling == AIL_TILING_LINEAR &&
       (dst_base & (src_block_B - 1)) != 0)
      return false;

   const uint32_t max_groups_x =
      dev->vk.physical->properties.maxComputeWorkGroupCount[0];
   const uint32_t max_groups_y =
      dev->vk.physical->properties.maxComputeWorkGroupCount[1];
   const uint32_t max_groups_z =
      dev->vk.physical->properties.maxComputeWorkGroupCount[2];
   if (!max_groups_x || !max_groups_y || !max_groups_z)
      return false;

   const bool src_is_3d = src->vk.image_type == VK_IMAGE_TYPE_3D;
   const bool dst_is_3d = dst->vk.image_type == VK_IMAGE_TYPE_3D;

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageCopy2 *region = &info->pRegions[r];
      if (region->srcSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          region->dstSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          region->srcSubresource.mipLevel >= src->vk.mip_levels ||
          region->dstSubresource.mipLevel >= dst->vk.mip_levels)
         return false;

      struct hk_g17p_image_copy_element_plan plan;
      if (!hk_g17p_image_copy_element_plan(src->vk.format, dst->vk.format,
                                           region, &plan))
         return false;

      uint32_t storage_B;
      if (!hk_g17p_image_copy_storage_block(
             plan.block_size_B, ail_get_blocksize_B(src_layout),
             ail_get_blocksize_B(dst_layout), &storage_B) ||
          storage_B != src_block_B)
         return false;

      const uint32_t src_level = region->srcSubresource.mipLevel;
      const uint32_t dst_level = region->dstSubresource.mipLevel;
      const uint32_t src_mip_w = u_minify(src_layout->width_px, src_level);
      const uint32_t src_mip_h = u_minify(src_layout->height_px, src_level);
      if (plan.src_x_el > src_mip_w || plan.width_el > src_mip_w - plan.src_x_el ||
          plan.src_y_el > src_mip_h || plan.height_el > src_mip_h - plan.src_y_el)
         return false;

      const uint32_t dst_mip_w_el = DIV_ROUND_UP(
         u_minify(dst_layout->width_px, dst_level),
         util_format_get_blockwidth(dst_layout->format));
      const uint32_t dst_mip_h_el = DIV_ROUND_UP(
         u_minify(dst_layout->height_px, dst_level),
         util_format_get_blockheight(dst_layout->format));
      if (plan.dst_x_el > dst_mip_w_el ||
          plan.width_el > dst_mip_w_el - plan.dst_x_el ||
          plan.dst_y_el > dst_mip_h_el ||
          plan.height_el > dst_mip_h_el - plan.dst_y_el)
         return false;

      const uint32_t src_slices =
         src_is_3d ? region->extent.depth
                   : vk_image_subresource_layer_count(
                        &src->vk, &region->srcSubresource);
      const uint32_t dst_slices =
         dst_is_3d ? region->extent.depth
                   : vk_image_subresource_layer_count(
                        &dst->vk, &region->dstSubresource);
      VkImageCopy2 last;
      if (!src_slices ||
          !hk_g17p_image_copy_slice(dev->dev.chip, src->vk.image_type,
                                    dst->vk.image_type, src_slices, dst_slices,
                                    region, src_slices - 1, &last))
         return false;

      const uint32_t src_first =
         src_is_3d ? (uint32_t)region->srcOffset.z
                   : region->srcSubresource.baseArrayLayer;
      const uint32_t dst_first =
         dst_is_3d ? (uint32_t)region->dstOffset.z
                   : region->dstSubresource.baseArrayLayer;
      const uint32_t src_max_slices =
         src_is_3d ? u_minify(src->vk.extent.depth, src_level)
                   : src->vk.array_layers;
      const uint32_t dst_max_slices =
         dst_is_3d ? u_minify(dst->vk.extent.depth, dst_level)
                   : dst->vk.array_layers;
      if (src_first > src_max_slices || src_slices > src_max_slices - src_first ||
          dst_first > dst_max_slices || dst_slices > dst_max_slices - dst_first)
         return false;

      if (dst_slices > 1 && !dst_layout->layer_stride_B)
         return false;

      if (dst_layout->tiling == AIL_TILING_GPU) {
         if (ail_get_level_size_B(dst_layout, dst_level) > UINT32_MAX)
            return false;
         const struct ail_tile dst_tile = dst_layout->tilesize_el[dst_level];
         struct hk_g17p_tile_address_config dst_tile_config;
         if (!hk_g17p_tile_address_config_init(
                dst_layout->stride_el[dst_level], dst_tile.width_el,
                dst_tile.height_el, &dst_tile_config))
            return false;
      } else {
         if (dst_level != 0)
            return false;
         const uint64_t pitch_B = ail_get_linear_stride_B(dst_layout, dst_level);
         if (!pitch_B || pitch_B > UINT32_MAX ||
             (pitch_B & (src_block_B - 1)) != 0 ||
             (dst_slices > 1 && (dst_layout->layer_stride_B & (src_block_B - 1)) != 0))
            return false;
      }

      if (DIV_ROUND_UP(plan.width_el, HK_G17P_COMP_SRC_COPY_WG_SIZE) >
             max_groups_x ||
          DIV_ROUND_UP(plan.height_el, HK_G17P_COMP_SRC_COPY_WG_SIZE) >
             max_groups_y)
         return false;
   }

   return true;
}

static void
hk_g17p_copy_comp_src_image(struct hk_cmd_buffer *cmd, struct hk_image *src,
                            struct hk_image *dst, const VkCopyImageInfo2 *info)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkCommandBuffer handle = vk_command_buffer_to_handle(&cmd->vk);
   const struct ail_layout *src_layout = &src->planes[0].layout;
   const struct ail_layout *dst_layout = &dst->planes[0].layout;
   const bool src_is_3d = src->vk.image_type == VK_IMAGE_TYPE_3D;
   const bool dst_is_3d = dst->vk.image_type == VK_IMAGE_TYPE_3D;
   const bool dst_tiled = dst_layout->tiling == AIL_TILING_GPU;
   const uint32_t max_groups_z =
      dev->vk.physical->properties.maxComputeWorkGroupCount[2];

   enum hk_g17p_comp_src_copy_mode mode;
   VkFormat view_fmt;
   uint32_t src_block_B;
   ASSERTED const bool fmt_ok =
      hk_g17p_comp_src_copy_format(src->vk.format, &mode, &view_fmt,
                                   &src_block_B);
   assert(fmt_ok);

   const struct hk_g17p_comp_src_copy_key key = {
      .key_type = HK_META_OBJECT_KEY_G17P_COMP_SRC_COPY,
      .mode = (uint8_t)mode,
      .src_is_3d = src_is_3d,
      .dst_tiled = dst_tiled,
   };
   VkPipelineLayout layout;
   VkPipeline pipeline;
   VkResult result =
      hk_g17p_comp_src_copy_pipeline(dev, &key, &layout, &pipeline);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   const uint64_t src_base = hk_image_base_address(src, 0);
   const uint64_t dst_base = hk_image_base_address(dst, 0);

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageCopy2 *region = &info->pRegions[r];
      const uint32_t src_level = region->srcSubresource.mipLevel;
      const uint32_t dst_level = region->dstSubresource.mipLevel;
      struct hk_g17p_image_copy_element_plan plan;
      ASSERTED const bool planned = hk_g17p_image_copy_element_plan(
         src->vk.format, dst->vk.format, region, &plan);
      assert(planned);

      struct hk_g17p_tile_address_config dst_tile_config = {0};
      uint32_t dst_pitch_or_tpr;
      if (dst_tiled) {
         const struct ail_tile dst_tile = dst_layout->tilesize_el[dst_level];
         ASSERTED const bool addressed = hk_g17p_tile_address_config_init(
            dst_layout->stride_el[dst_level], dst_tile.width_el,
            dst_tile.height_el, &dst_tile_config);
         assert(addressed);
         dst_pitch_or_tpr = dst_tile_config.tiles_per_row;
      } else {
         dst_pitch_or_tpr =
            (uint32_t)ail_get_linear_stride_B(dst_layout, dst_level);
      }

      const uint32_t src_slices =
         src_is_3d ? region->extent.depth
                   : vk_image_subresource_layer_count(
                        &src->vk, &region->srcSubresource);
      const uint32_t src_first =
         src_is_3d ? (uint32_t)region->srcOffset.z
                   : region->srcSubresource.baseArrayLayer;
      const uint32_t dst_first =
         dst_is_3d ? (uint32_t)region->dstOffset.z
                   : region->dstSubresource.baseArrayLayer;

      const uint32_t groups_x =
         DIV_ROUND_UP(plan.width_el, HK_G17P_COMP_SRC_COPY_WG_SIZE);
      const uint32_t groups_y =
         DIV_ROUND_UP(plan.height_el, HK_G17P_COMP_SRC_COPY_WG_SIZE);

      for (uint32_t slice_off = 0; slice_off < src_slices;
           slice_off += max_groups_z) {
         const uint32_t batch_slices =
            MIN2(src_slices - slice_off, max_groups_z);

         VkImageView src_view;
         const VkImageViewUsageCreateInfo src_view_usage = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
         };
         const VkImageViewCreateInfo src_view_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
            .pNext = &src_view_usage,
            .image = hk_image_to_handle(src),
            .viewType = src_is_3d ? VK_IMAGE_VIEW_TYPE_3D
                                  : VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            .format = view_fmt,
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .baseMipLevel = src_level,
               .levelCount = 1,
               .baseArrayLayer = src_is_3d ? 0 : (src_first + slice_off),
               .layerCount = src_is_3d ? 1 : batch_slices,
            },
         };
         result = vk_meta_create_image_view(&cmd->vk, &dev->meta,
                                            &src_view_info, &src_view);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }

         const VkDescriptorImageInfo src_info = {
            .imageLayout = info->srcImageLayout,
            .imageView = src_view,
         };
         const VkWriteDescriptorSet write = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstBinding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .descriptorCount = 1,
            .pImageInfo = &src_info,
         };

         const struct hk_g17p_comp_src_copy_push push = {
            .dst_addr = dst_base + ail_get_layer_level_B(
                                      dst_layout, dst_first + slice_off,
                                      dst_level),
            .dst_slice_stride_B =
               batch_slices > 1 ? dst_layout->layer_stride_B : 0,
            .width_el = plan.width_el,
            .height_el = plan.height_el,
            .src_x0 = plan.src_x_el,
            .src_y0 = plan.src_y_el,
            .dst_x0 = plan.dst_x_el,
            .dst_y0 = plan.dst_y_el,
            .dst_pitch_or_tpr = dst_pitch_or_tpr,
            .dst_tile_w_log2 = dst_tile_config.tile_width_log2,
            .dst_tile_h_log2 = dst_tile_config.tile_height_log2,
            .src_slice_base = src_is_3d ? (src_first + slice_off) : 0,
            .slice_count = batch_slices,
         };

         disp->CmdBindPipeline(handle, VK_PIPELINE_BIND_POINT_COMPUTE,
                               pipeline);
         disp->CmdPushDescriptorSetKHR(handle, VK_PIPELINE_BIND_POINT_COMPUTE,
                                       layout, 0, 1, &write);
         disp->CmdPushConstants(handle, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                sizeof(push), &push);

         hk_meta_reserve_compute_attachment_pair(cmd, src_base,
                                                 src_layout->size_B, dst_base,
                                                 dst_layout->size_B);
         disp->CmdDispatch(handle, groups_x, groups_y, batch_slices);
         hk_meta_record_compute_attachment_pair(cmd, src_base,
                                                src_layout->size_B, dst_base,
                                                dst_layout->size_B);
      }
   }
}

/*
 * AGX3 Gen10 compute image-to-image copy into losslessly compressed colour
 * destinations.
 *
 * On Gen10 (M5 and G18G), raw byte-copying compressed metadata leaves stale
 * texture-cache lines on previously sampled targets
 * (agx_chip_raw_metadata_writes_stale()), so compressed-destination
 * vkCmdCopyImage2 otherwise falls all the way back to one graphics render pass
 * per slice/mip (VDM + tiler + ISP + CDM/VDM sync bubbles). Gen10 compressed
 * storage PBE descriptors write compressed 16x16 (and 16x8 for 16B) blocks and
 * maintain cache-coherent metadata directly from compute.
 *
 * Each 16x16 workgroup iterates in Morton order aligned to 16-texel boundaries
 * so every 32-lane warp writes one contiguous 8x4 subtile strictly inside a
 * single compression block with zero cross-workgroup block contention. Both
 * same-class copies (zero bit repack) and cross-class format-compatible casts
 * preserve all raw texel bits losslessly.
 */
#define HK_AGX3_GEN10_COPY_IMAGE_WG_SIZE 16

struct hk_agx3_gen10_copy_image_key {
   enum hk_meta_object_key_type key_type;
   uint8_t src_mode;
   uint8_t dst_mode;
   bool src_is_3d;
   uint8_t pad;
};
static_assert(sizeof(struct hk_agx3_gen10_copy_image_key) == 8,
              "AGX3 Gen10 copy image key must have no implicit padding");

struct hk_agx3_gen10_copy_image_push {
   uint32_t tile_x0;
   uint32_t tile_y0;
   uint32_t src_x0;
   uint32_t src_y0;
   uint32_t dst_x0;
   uint32_t dst_y0;
   uint32_t width;
   uint32_t height;
   uint32_t src_z;
   uint32_t pad;
};
static_assert(sizeof(struct hk_agx3_gen10_copy_image_push) == 40,
              "AGX3 Gen10 copy image push data must be tightly packed");

#define gen10_copy_push(b, field)                                              \
   nir_load_push_constant(                                                     \
      b, 1,                                                                    \
      sizeof(((struct hk_agx3_gen10_copy_image_push *)0)->field) * 8,          \
      nir_imm_int(b, offsetof(struct hk_agx3_gen10_copy_image_push, field)))

static VkFormat
hk_agx3_gen10_copy_mode_view_format(enum hk_g17p_comp_src_copy_mode mode)
{
   switch (mode) {
   case HK_G17P_COMP_SRC_COPY_R8:
      return VK_FORMAT_R8_UINT;
   case HK_G17P_COMP_SRC_COPY_R8G8:
      return VK_FORMAT_R8G8_UINT;
   case HK_G17P_COMP_SRC_COPY_R16:
      return VK_FORMAT_R16_UINT;
   case HK_G17P_COMP_SRC_COPY_R8G8B8A8:
      return VK_FORMAT_R8G8B8A8_UINT;
   case HK_G17P_COMP_SRC_COPY_R16G16:
      return VK_FORMAT_R16G16_UINT;
   case HK_G17P_COMP_SRC_COPY_R32:
      return VK_FORMAT_R32_UINT;
   case HK_G17P_COMP_SRC_COPY_R10G10B10A2:
      return VK_FORMAT_A2B10G10R10_UINT_PACK32;
   case HK_G17P_COMP_SRC_COPY_R16G16B16A16:
      return VK_FORMAT_R16G16B16A16_UINT;
   case HK_G17P_COMP_SRC_COPY_R32G32:
      return VK_FORMAT_R32G32_UINT;
   case HK_G17P_COMP_SRC_COPY_R32G32B32A32:
      return VK_FORMAT_R32G32B32A32_UINT;
   default:
      UNREACHABLE("invalid Gen10 copy mode");
   }
}

static nir_def *
hk_agx3_gen10_copy_repack(nir_builder *b,
                          enum hk_g17p_comp_src_copy_mode src_mode,
                          enum hk_g17p_comp_src_copy_mode dst_mode,
                          nir_def *v, nir_def *zero)
{
   if (src_mode == dst_mode)
      return v;

   nir_def *raw = NULL;
   switch (src_mode) {
   case HK_G17P_COMP_SRC_COPY_R8G8:
      raw = nir_ior(
         b, nir_iand_imm(b, nir_channel(b, v, 0), 0xff),
         nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 1), 0xff), 8));
      break;
   case HK_G17P_COMP_SRC_COPY_R16:
      raw = nir_iand_imm(b, nir_channel(b, v, 0), 0xffff);
      break;
   case HK_G17P_COMP_SRC_COPY_R8G8B8A8:
      raw = nir_ior(
         b,
         nir_ior(
            b, nir_iand_imm(b, nir_channel(b, v, 0), 0xff),
            nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 1), 0xff), 8)),
         nir_ior(
            b,
            nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 2), 0xff), 16),
            nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 3), 0xff), 24)));
      break;
   case HK_G17P_COMP_SRC_COPY_R16G16:
      raw = nir_ior(
         b, nir_iand_imm(b, nir_channel(b, v, 0), 0xffff),
         nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 1), 0xffff), 16));
      break;
   case HK_G17P_COMP_SRC_COPY_R32:
      raw = nir_channel(b, v, 0);
      break;
   case HK_G17P_COMP_SRC_COPY_R10G10B10A2:
      raw = nir_ior(
         b,
         nir_ior(
            b, nir_iand_imm(b, nir_channel(b, v, 0), 0x3ff),
            nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 1), 0x3ff), 10)),
         nir_ior(
            b,
            nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 2), 0x3ff), 20),
            nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 3), 0x3), 30)));
      break;
   case HK_G17P_COMP_SRC_COPY_R16G16B16A16: {
      nir_def *lo = nir_ior(
         b, nir_iand_imm(b, nir_channel(b, v, 0), 0xffff),
         nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 1), 0xffff), 16));
      nir_def *hi = nir_ior(
         b, nir_iand_imm(b, nir_channel(b, v, 2), 0xffff),
         nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 3), 0xffff), 16));
      raw = nir_vec2(b, lo, hi);
      break;
   }
   case HK_G17P_COMP_SRC_COPY_R32G32:
      raw = nir_vec2(b, nir_channel(b, v, 0), nir_channel(b, v, 1));
      break;
   default:
      UNREACHABLE("unexpected cross-class Gen10 copy source mode");
   }

   switch (dst_mode) {
   case HK_G17P_COMP_SRC_COPY_R8G8:
      return nir_vec4(b, nir_iand_imm(b, raw, 0xff),
                      nir_iand_imm(b, nir_ushr_imm(b, raw, 8), 0xff), zero,
                      zero);
   case HK_G17P_COMP_SRC_COPY_R16:
      return nir_vec4(b, nir_iand_imm(b, raw, 0xffff), zero, zero, zero);
   case HK_G17P_COMP_SRC_COPY_R8G8B8A8:
      return nir_vec4(b, nir_iand_imm(b, raw, 0xff),
                      nir_iand_imm(b, nir_ushr_imm(b, raw, 8), 0xff),
                      nir_iand_imm(b, nir_ushr_imm(b, raw, 16), 0xff),
                      nir_ushr_imm(b, raw, 24));
   case HK_G17P_COMP_SRC_COPY_R16G16:
      return nir_vec4(b, nir_iand_imm(b, raw, 0xffff), nir_ushr_imm(b, raw, 16),
                      zero, zero);
   case HK_G17P_COMP_SRC_COPY_R32:
      return nir_vec4(b, raw, zero, zero, zero);
   case HK_G17P_COMP_SRC_COPY_R10G10B10A2:
      return nir_vec4(b, nir_iand_imm(b, raw, 0x3ff),
                      nir_iand_imm(b, nir_ushr_imm(b, raw, 10), 0x3ff),
                      nir_iand_imm(b, nir_ushr_imm(b, raw, 20), 0x3ff),
                      nir_ushr_imm(b, raw, 30));
   case HK_G17P_COMP_SRC_COPY_R16G16B16A16: {
      nir_def *w0 = nir_channel(b, raw, 0);
      nir_def *w1 = nir_channel(b, raw, 1);
      return nir_vec4(b, nir_iand_imm(b, w0, 0xffff), nir_ushr_imm(b, w0, 16),
                      nir_iand_imm(b, w1, 0xffff), nir_ushr_imm(b, w1, 16));
   }
   case HK_G17P_COMP_SRC_COPY_R32G32:
      return nir_vec4(b, nir_channel(b, raw, 0), nir_channel(b, raw, 1), zero,
                      zero);
   default:
      UNREACHABLE("unexpected cross-class Gen10 copy destination mode");
   }
}

static nir_shader *
build_agx3_gen10_copy_image_shader(
   const struct hk_agx3_gen10_copy_image_key *key)
{
   nir_builder build = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "hk-agx3-gen10-copy-image");
   nir_builder *b = &build;
   b->shader->info.workgroup_size[0] = HK_AGX3_GEN10_COPY_IMAGE_WG_SIZE;
   b->shader->info.workgroup_size[1] = HK_AGX3_GEN10_COPY_IMAGE_WG_SIZE;
   b->shader->info.workgroup_size[2] = 1;

   const enum glsl_sampler_dim src_dim =
      key->src_is_3d ? GLSL_SAMPLER_DIM_3D : GLSL_SAMPLER_DIM_2D;
   nir_variable *src_tex = nir_variable_create(
      b->shader, nir_var_uniform,
      glsl_sampler_type(src_dim, false, false, GLSL_TYPE_UINT), "source");
   src_tex->data.descriptor_set = 0;
   src_tex->data.binding = 0;

   const enum hk_g17p_comp_src_copy_mode dst_mode =
      (enum hk_g17p_comp_src_copy_mode)key->dst_mode;
   const enum pipe_format dst_p_format =
      hk_format_to_pipe_format(hk_agx3_gen10_copy_mode_view_format(dst_mode));

   nir_variable *dst_img = nir_variable_create(
      b->shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT), "dest");
   dst_img->data.descriptor_set = 0;
   dst_img->data.binding = 1;
   dst_img->data.image.format = dst_p_format;
   dst_img->data.access = ACCESS_NON_READABLE;

   nir_def *lid = nir_load_local_invocation_id(b);
   nir_def *wg = nir_load_workgroup_id(b);
   nir_def *inv =
      nir_ior(b, nir_channel(b, lid, 0),
              nir_ishl_imm(b, nir_channel(b, lid, 1), 4));
   nir_def *px = nir_iadd(
      b,
      nir_iadd(b, gen10_copy_push(b, tile_x0),
               nir_ishl_imm(b, nir_channel(b, wg, 0), 4)),
      hk_nir_compact_bits_8(b, inv));
   nir_def *py = nir_iadd(
      b,
      nir_iadd(b, gen10_copy_push(b, tile_y0),
               nir_ishl_imm(b, nir_channel(b, wg, 1), 4)),
      hk_nir_compact_bits_8(b, nir_ushr_imm(b, inv, 1)));

   nir_def *dx = nir_isub(b, px, gen10_copy_push(b, dst_x0));
   nir_def *dy = nir_isub(b, py, gen10_copy_push(b, dst_y0));
   nir_if *bounds_if = nir_push_if(
      b, nir_iand(b, nir_ult(b, dx, gen10_copy_push(b, width)),
                  nir_ult(b, dy, gen10_copy_push(b, height))));
   bounds_if->control = nir_selection_control_dont_flatten;
   {
      nir_def *zero = nir_imm_int(b, 0);
      nir_def *sx = nir_iadd(b, gen10_copy_push(b, src_x0), dx);
      nir_def *sy = nir_iadd(b, gen10_copy_push(b, src_y0), dy);
      nir_def *coord = key->src_is_3d
                          ? nir_vec3(b, sx, sy, gen10_copy_push(b, src_z))
                          : nir_vec2(b, sx, sy);
      nir_def *v = nir_txf(b, coord,
                           .texture_deref = nir_build_deref_var(b, src_tex));
      nir_def_as_tex(v)->backend_flags = AGX_TEXTURE_FLAG_NO_CLAMP;

      nir_def *val = hk_agx3_gen10_copy_repack(
         b, (enum hk_g17p_comp_src_copy_mode)key->src_mode, dst_mode, v, zero);
      nir_image_deref_store(
         b, &nir_build_deref_var(b, dst_img)->def,
         nir_vec4(b, px, py, zero, zero), zero, val, zero,
         .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = false,
         .format = dst_p_format, .src_type = nir_type_uint32);
   }
   nir_pop_if(b, bounds_if);

   return b->shader;
}

#undef gen10_copy_push

static VkResult
hk_agx3_gen10_copy_image_pipeline(
   struct hk_device *dev, const struct hk_agx3_gen10_copy_image_key *key,
   VkPipelineLayout *layout_out, VkPipeline *pipeline_out)
{
   const VkDescriptorSetLayoutBinding bindings[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   };
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(struct hk_agx3_gen10_copy_image_push),
   };
   static const char layout_key[] = "hk-agx3-gen10-copy-image-layout";

   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, &set_info, &push_range, layout_key,
      sizeof(layout_key), layout_out);
   if (unlikely(result != VK_SUCCESS))
      return result;

   VkPipeline cached = vk_meta_lookup_pipeline(&dev->meta, key, sizeof(*key));
   if (cached != VK_NULL_HANDLE) {
      *pipeline_out = cached;
      return VK_SUCCESS;
   }

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_agx3_gen10_copy_image_shader(key),
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_info,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *layout_out,
   };

   result = vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &info, key,
                                            sizeof(*key), pipeline_out);
   ralloc_free(nir_info.nir);
   return result;
}

static bool
hk_agx3_gen10_copy_compressed_image_supported(const struct hk_cmd_buffer *cmd,
                                              const struct hk_image *src,
                                              const struct hk_image *dst,
                                              const VkCopyImageInfo2 *info)
{
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool src_is_3d = src->vk.image_type == VK_IMAGE_TYPE_3D;
   const bool dst_is_3d = dst->vk.image_type == VK_IMAGE_TYPE_3D;
   if (!hk_agx3_compressed_buf2img_chip_supported(dev->dev.chip) ||
       !hk_chip_supports_compressed_storage_pbe(dev->dev.chip) ||
       info->regionCount == 0 ||
       src->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       dst->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       src->plane_count != 1 || dst->plane_count != 1 ||
       src->planes[0].sparse_map || dst->planes[0].sparse_map ||
       (src->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) ||
       (dst->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) ||
       (src->vk.image_type != VK_IMAGE_TYPE_2D && !src_is_3d) ||
       (dst->vk.image_type != VK_IMAGE_TYPE_2D &&
        !(dst_is_3d && dst->vk.mip_levels == 1)) ||
       !hk_g17p_transfer_src_layout_supported(info->srcImageLayout) ||
       !hk_g17p_transfer_dst_layout_supported(info->dstImageLayout))
      return false;

   const struct ail_layout *src_layout = &src->planes[0].layout;
   const struct ail_layout *dst_layout = &dst->planes[0].layout;
   if (dst_layout->tiling != AIL_TILING_GPU || !dst_layout->compressed)
      return false;

   if (src_layout->tiling == AIL_TILING_LINEAR) {
      const uint32_t lin_stride = ail_get_linear_stride_B(src_layout, 0);
      if (src_is_3d || src_layout->compressed || src_layout->levels != 1 ||
          lin_stride < 16u || (lin_stride & 0xfu) != 0 ||
          ((lin_stride - 16u) >> 4) > 0xffffu)
         return false;
   } else if (src_layout->tiling != AIL_TILING_GPU) {
      return false;
   }

   if (vk_format_is_depth_or_stencil(src->vk.format) ||
       vk_format_is_depth_or_stencil(dst->vk.format) ||
       vk_format_is_block_compressed(src->vk.format) ||
       vk_format_is_block_compressed(dst->vk.format) ||
       vk_format_get_blockwidth(src->vk.format) != 1 ||
       vk_format_get_blockheight(src->vk.format) != 1 ||
       vk_format_get_blockwidth(dst->vk.format) != 1 ||
       vk_format_get_blockheight(dst->vk.format) != 1)
      return false;

   enum hk_g17p_comp_src_copy_mode src_mode, dst_mode;
   VkFormat src_view_fmt, dst_view_fmt;
   uint32_t src_block_B, dst_block_B;
   if (!hk_g17p_comp_src_copy_format(src->vk.format, &src_mode, &src_view_fmt,
                                     &src_block_B) ||
       !hk_g17p_comp_src_copy_format(dst->vk.format, &dst_mode, &dst_view_fmt,
                                     &dst_block_B) ||
       src_block_B != dst_block_B ||
       !hk_agx3_gen10_copy_view_format_supported(dst_view_fmt) ||
       ail_get_blocksize_B(src_layout) != src_block_B ||
       ail_get_blocksize_B(dst_layout) != dst_block_B ||
       !ail_is_view_compatible(src_layout,
                               hk_format_to_pipe_format(src_view_fmt)) ||
       !ail_is_view_compatible(dst_layout,
                               hk_format_to_pipe_format(dst_view_fmt)))
      return false;

   const uint64_t src_base = hk_image_base_address(src, 0);
   const uint64_t dst_base = hk_image_base_address(dst, 0);
   if (!src_base || !dst_base || (src_base & 0xfu) != 0 ||
       (src_layout->compressed &&
        ((src_base + src_layout->metadata_offset_B) & 0xfu) != 0) ||
       (dst_base & 0x3fu) != 0 ||
       ((dst_base + dst_layout->metadata_offset_B) & 0xfu) != 0)
      return false;
   if (src != dst &&
       (__atomic_load_n(&src->has_va_alias, __ATOMIC_SEQ_CST) != 0 ||
        __atomic_load_n(&dst->has_va_alias, __ATOMIC_SEQ_CST) != 0 ||
        hk_g17p_va_ranges_overlap(src_base, src_layout->size_B,
                                  dst_base, dst_layout->size_B)))
      return false;

   const uint32_t max_gx =
      dev->vk.physical->properties.maxComputeWorkGroupCount[0];
   const uint32_t max_gy =
      dev->vk.physical->properties.maxComputeWorkGroupCount[1];
   if (!max_gx || !max_gy)
      return false;

   const bool queue_has_graphics = hk_cmd_queue_has_graphics(cmd);
   const uint64_t max_gen10_pixels = hk_fs2cs_max_pixels(dev->dev.chip);
   const bool array_to_volume = src_is_3d != dst_is_3d;

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageCopy2 *region = &info->pRegions[r];
      if (region->srcSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          region->dstSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          region->srcSubresource.mipLevel >= src->vk.mip_levels ||
          region->dstSubresource.mipLevel >= dst->vk.mip_levels)
         return false;

      struct hk_g17p_image_copy_element_plan plan;
      if (!hk_g17p_image_copy_element_plan(src->vk.format, dst->vk.format,
                                           region, &plan))
         return false;

      uint32_t storage_B;
      if (!hk_g17p_image_copy_storage_block(
             plan.block_size_B, ail_get_blocksize_B(src_layout),
             ail_get_blocksize_B(dst_layout), &storage_B) ||
          storage_B != src_block_B)
         return false;

      const uint32_t src_level = region->srcSubresource.mipLevel;
      const uint32_t dst_level = region->dstSubresource.mipLevel;
      const uint32_t src_mip_w = u_minify(src_layout->width_px, src_level);
      const uint32_t src_mip_h = u_minify(src_layout->height_px, src_level);
      const uint32_t dst_mip_w = u_minify(dst_layout->width_px, dst_level);
      const uint32_t dst_mip_h = u_minify(dst_layout->height_px, dst_level);
      if (plan.src_x_el > src_mip_w ||
          plan.width_el > src_mip_w - plan.src_x_el ||
          plan.src_y_el > src_mip_h ||
          plan.height_el > src_mip_h - plan.src_y_el ||
          plan.dst_x_el > dst_mip_w ||
          plan.width_el > dst_mip_w - plan.dst_x_el ||
          plan.dst_y_el > dst_mip_h ||
          plan.height_el > dst_mip_h - plan.dst_y_el)
         return false;

      const uint32_t src_slices =
         src_is_3d ? region->extent.depth
                   : vk_image_subresource_layer_count(
                        &src->vk, &region->srcSubresource);
      const uint32_t dst_slices =
         dst_is_3d ? region->extent.depth
                   : vk_image_subresource_layer_count(
                        &dst->vk, &region->dstSubresource);
      VkImageCopy2 last;
      if (!src_slices ||
          !hk_g17p_image_copy_slice(dev->dev.chip, src->vk.image_type,
                                    dst->vk.image_type, src_slices, dst_slices,
                                    region, src_slices - 1, &last))
         return false;

      const uint32_t src_first =
         src_is_3d ? (uint32_t)region->srcOffset.z
                   : region->srcSubresource.baseArrayLayer;
      const uint32_t dst_first =
         dst_is_3d ? (uint32_t)region->dstOffset.z
                   : region->dstSubresource.baseArrayLayer;
      const uint32_t src_max_slices =
         src_is_3d ? u_minify(src->vk.extent.depth, src_level)
                   : src->vk.array_layers;
      const uint32_t dst_max_slices =
         dst_is_3d ? u_minify(dst->vk.extent.depth, dst_level)
                   : dst->vk.array_layers;
      if (src_first > src_max_slices || src_slices > src_max_slices - src_first ||
          dst_first > dst_max_slices || dst_slices > dst_max_slices - dst_first)
         return false;

      if ((src_first > 0 || src_slices > 1) && !src_is_3d &&
          (!src_layout->layer_stride_B ||
           (src_layout->layer_stride_B & 0xfu) != 0 ||
           (src_layout->compressed &&
            (!src_layout->compression_layer_stride_B ||
             (src_layout->compression_layer_stride_B & 0xfu) != 0))))
         return false;
      if ((dst_first > 0 || dst_slices > 1) &&
          (!dst_layout->layer_stride_B ||
           (dst_layout->layer_stride_B & 0x3fu) != 0 ||
           !dst_layout->compression_layer_stride_B ||
           (dst_layout->compression_layer_stride_B & 0xfu) != 0))
         return false;

      struct hk_agx3_gen10_copy_grid grid;
      if (!hk_agx3_gen10_copy_grid_init(plan.dst_x_el, plan.dst_y_el,
                                        plan.width_el, plan.height_el,
                                        max_gx, max_gy, &grid))
         return false;

      if (queue_has_graphics) {
         const uint64_t slice_px = (uint64_t)plan.width_el * plan.height_el;
         const uint32_t pass_slices = array_to_volume ? 1u : dst_slices;
         const uint64_t pass_px =
            pass_slices && slice_px > UINT64_MAX / pass_slices
               ? UINT64_MAX
               : slice_px * pass_slices;
         if (hk_gen10_compressed_transfer_use_tile_pass(
                pass_px, max_gen10_pixels, true))
            return false;
      }

      if (src == dst) {
         for (uint32_t s = 0; s < info->regionCount; ++s) {
            const VkImageCopy2 *sr = &info->pRegions[s];
            if (sr->srcSubresource.mipLevel != dst_level)
               continue;
            const uint32_t sr_first =
               src_is_3d ? (uint32_t)sr->srcOffset.z
                         : sr->srcSubresource.baseArrayLayer;
            const uint32_t sr_slices =
               src_is_3d ? sr->extent.depth
                         : vk_image_subresource_layer_count(
                              &src->vk, &sr->srcSubresource);
            if (sr_first < dst_first + dst_slices &&
                dst_first < sr_first + sr_slices)
               return false;
         }
      }
   }

   return true;
}

static void
hk_agx3_gen10_copy_compressed_image(struct hk_cmd_buffer *cmd,
                                    struct hk_image *src, struct hk_image *dst,
                                    const VkCopyImageInfo2 *info)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   const struct vk_physical_device *pdev = dev->vk.physical;
   VkCommandBuffer handle = vk_command_buffer_to_handle(&cmd->vk);
   const struct ail_layout *src_layout = &src->planes[0].layout;
   const struct ail_layout *dst_layout = &dst->planes[0].layout;
   const bool src_is_3d = src->vk.image_type == VK_IMAGE_TYPE_3D;
   const bool dst_is_3d = dst->vk.image_type == VK_IMAGE_TYPE_3D;

   enum hk_g17p_comp_src_copy_mode src_mode, dst_mode;
   VkFormat src_view_fmt, dst_view_fmt;
   uint32_t src_block_B, dst_block_B;
   ASSERTED const bool src_ok = hk_g17p_comp_src_copy_format(
      src->vk.format, &src_mode, &src_view_fmt, &src_block_B);
   ASSERTED const bool dst_ok = hk_g17p_comp_src_copy_format(
      dst->vk.format, &dst_mode, &dst_view_fmt, &dst_block_B);
   assert(src_ok && dst_ok && src_block_B == dst_block_B);

   const struct hk_agx3_gen10_copy_image_key key = {
      .key_type = HK_META_OBJECT_KEY_AGX3_GEN10_COPY_IMAGE,
      .src_mode = (uint8_t)src_mode,
      .dst_mode = (uint8_t)dst_mode,
      .src_is_3d = src_is_3d,
   };
   VkPipelineLayout layout;
   VkPipeline pipeline;
   VkResult result =
      hk_agx3_gen10_copy_image_pipeline(dev, &key, &layout, &pipeline);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   disp->CmdBindPipeline(handle, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

   const uint64_t src_base = hk_image_base_address(src, 0);
   const uint64_t dst_base = hk_image_base_address(dst, 0);
   VkImageView cached_src_3d_view = VK_NULL_HANDLE;
   uint32_t cached_src_3d_level = UINT32_MAX;
   struct hk_agx3_gen10_copy_rect batch_rects[64];
   uint32_t batch_count = 0;

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageCopy2 *region = &info->pRegions[r];
      const uint32_t src_level = region->srcSubresource.mipLevel;
      const uint32_t dst_level = region->dstSubresource.mipLevel;
      struct hk_g17p_image_copy_element_plan plan;
      ASSERTED const bool planned = hk_g17p_image_copy_element_plan(
         src->vk.format, dst->vk.format, region, &plan);
      assert(planned);

      struct hk_agx3_gen10_copy_grid grid;
      ASSERTED const bool gridded = hk_agx3_gen10_copy_grid_init(
         plan.dst_x_el, plan.dst_y_el, plan.width_el, plan.height_el,
         pdev->properties.maxComputeWorkGroupCount[0],
         pdev->properties.maxComputeWorkGroupCount[1], &grid);
      assert(gridded);

      const uint32_t slices =
         src_is_3d ? region->extent.depth
                   : vk_image_subresource_layer_count(
                        &src->vk, &region->srcSubresource);
      const uint32_t src_first =
         src_is_3d ? (uint32_t)region->srcOffset.z
                   : region->srcSubresource.baseArrayLayer;
      const uint32_t dst_first =
         dst_is_3d ? (uint32_t)region->dstOffset.z
                   : region->dstSubresource.baseArrayLayer;

      if (src_is_3d && src_level != cached_src_3d_level) {
         const VkImageViewUsageCreateInfo src_view_usage = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
         };
         const VkImageViewCreateInfo src_view_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
            .pNext = &src_view_usage,
            .image = hk_image_to_handle(src),
            .viewType = VK_IMAGE_VIEW_TYPE_3D,
            .format = src_view_fmt,
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .baseMipLevel = src_level,
               .levelCount = 1,
               .baseArrayLayer = 0,
               .layerCount = 1,
            },
         };
         result = vk_meta_create_image_view(&cmd->vk, &dev->meta,
                                            &src_view_info,
                                            &cached_src_3d_view);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }
         cached_src_3d_level = src_level;
      }

      for (uint32_t s = 0; s < slices; ++s) {
         const uint32_t src_slice = src_first + s;
         const uint32_t dst_slice = dst_first + s;
         const struct hk_agx3_gen10_copy_rect cur_rect = {
            .level = dst_level,
            .layer = dst_slice,
            .tile_x0 = grid.tile_x0,
            .tile_y0 = grid.tile_y0,
            .groups_x = grid.groups_x,
            .groups_y = grid.groups_y,
         };
         if (hk_agx3_gen10_copy_needs_barrier(
                batch_rects, batch_count, ARRAY_SIZE(batch_rects), &cur_rect)) {
            const VkMemoryBarrier2 barrier = {
               .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
               .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
               .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
               .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
               .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            };
            const VkDependencyInfo dep = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .memoryBarrierCount = 1,
               .pMemoryBarriers = &barrier,
            };
            disp->CmdPipelineBarrier2(handle, &dep);
            batch_count = 0;
         }
         batch_rects[batch_count++] = cur_rect;

         VkImageView src_view = cached_src_3d_view;
         if (!src_is_3d) {
            const VkImageViewUsageCreateInfo src_view_usage = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
               .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
            };
            const VkImageViewCreateInfo src_view_info = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
               .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
               .pNext = &src_view_usage,
               .image = hk_image_to_handle(src),
               .viewType = VK_IMAGE_VIEW_TYPE_2D,
               .format = src_view_fmt,
               .subresourceRange = {
                  .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                  .baseMipLevel = src_level,
                  .levelCount = 1,
                  .baseArrayLayer = src_slice,
                  .layerCount = 1,
               },
            };
            result = vk_meta_create_image_view(&cmd->vk, &dev->meta,
                                               &src_view_info, &src_view);
            if (unlikely(result != VK_SUCCESS)) {
               vk_command_buffer_set_error(&cmd->vk, result);
               return;
            }
         }

         VkImageView dst_view;
         const VkImageViewUsageCreateInfo dst_view_usage = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            .usage = VK_IMAGE_USAGE_STORAGE_BIT,
         };
         const VkImageViewCreateInfo dst_view_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
            .pNext = &dst_view_usage,
            .image = hk_image_to_handle(dst),
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = dst_view_fmt,
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .baseMipLevel = dst_level,
               .levelCount = 1,
               .baseArrayLayer = dst_slice,
               .layerCount = 1,
            },
         };
         result = vk_meta_create_image_view(&cmd->vk, &dev->meta,
                                            &dst_view_info, &dst_view);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }

         const VkDescriptorImageInfo src_info = {
            .imageLayout = info->srcImageLayout,
            .imageView = src_view,
         };
         const VkDescriptorImageInfo dst_info = {
            .imageLayout = info->dstImageLayout,
            .imageView = dst_view,
         };
         const VkWriteDescriptorSet writes[2] = {
            {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstBinding = 0,
               .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
               .descriptorCount = 1,
               .pImageInfo = &src_info,
            },
            {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstBinding = 1,
               .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
               .descriptorCount = 1,
               .pImageInfo = &dst_info,
            },
         };
         disp->CmdPushDescriptorSetKHR(handle, VK_PIPELINE_BIND_POINT_COMPUTE,
                                       layout, 0, ARRAY_SIZE(writes), writes);

         const struct hk_agx3_gen10_copy_image_push push = {
            .tile_x0 = grid.tile_x0,
            .tile_y0 = grid.tile_y0,
            .src_x0 = plan.src_x_el,
            .src_y0 = plan.src_y_el,
            .dst_x0 = plan.dst_x_el,
            .dst_y0 = plan.dst_y_el,
            .width = plan.width_el,
            .height = plan.height_el,
            .src_z = src_is_3d ? src_slice : 0,
         };
         disp->CmdPushConstants(handle, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                sizeof(push), &push);

         hk_meta_reserve_compute_attachment_pair(cmd, src_base,
                                                 src_layout->size_B, dst_base,
                                                 dst_layout->size_B);
         disp->CmdDispatch(handle, grid.groups_x, grid.groups_y, 1);
         hk_meta_record_compute_attachment_pair(cmd, src_base,
                                                src_layout->size_B, dst_base,
                                                dst_layout->size_B);
      }
   }
}

/*
 * Bitwise image-to-image copy into losslessly compressed native AGX3B
 * (Gen9/HAL200) 2D / 2D-array destinations through the 32x32 compute
 * imageblock and compressed PBE block store (imgwblk).
 *
 * Replaces per-slice VDM+TA+3D graphics render passes for single-mip and
 * multi-layer/multi-mip compressed targets (including STORAGE_BIT UAV+RT
 * surfaces, sub-rects on 32x32 tile boundaries, linear-to-compressed,
 * 3D-slice-to-2D, and same-size cross-class format reinterpretation copies),
 * while reading and writing only compressed DRAM payloads.
 */
struct hk_g17p_block_copy_image_key {
   enum hk_meta_object_key_type key_type;
   uint8_t src_mode;
   uint8_t dst_mode;
   uint8_t src_is_3d;
   uint8_t exact_tile;
};
static_assert(sizeof(struct hk_g17p_block_copy_image_key) == 8,
              "G17P block copy key must have no implicit padding");

struct hk_g17p_block_copy_image_push {
   uint32_t src_x0;
   uint32_t src_y0;
   uint32_t src_z;
   uint32_t dst_x0;
   uint32_t dst_y0;
   uint32_t width;
   uint32_t height;
   uint32_t pad;
};
static_assert(sizeof(struct hk_g17p_block_copy_image_push) == 32,
              "G17P block copy push data must be tightly packed");

#define g17p_block_copy_push(b, field)                                         \
   nir_load_push_constant(                                                     \
      b, 1, sizeof(((struct hk_g17p_block_copy_image_push *)0)->field) * 8,    \
      nir_imm_int(b, offsetof(struct hk_g17p_block_copy_image_push, field)))

static enum pipe_format
hk_g17p_block_copy_imgwblk_format(enum hk_g17p_comp_src_copy_mode dst_mode)
{
   switch (dst_mode) {
   case HK_G17P_COMP_SRC_COPY_R8:
   case HK_G17P_COMP_SRC_COPY_R8G8:
   case HK_G17P_COMP_SRC_COPY_R8G8B8A8:
      return (enum pipe_format)AIL_ISA_FORMAT_I8;
   case HK_G17P_COMP_SRC_COPY_R16:
   case HK_G17P_COMP_SRC_COPY_R16G16:
   case HK_G17P_COMP_SRC_COPY_R16G16B16A16:
      /* IMGWBLK lane_class = 1 (0x15): 16-bit integer/float lanes. */
      return (enum pipe_format)AIL_ISA_FORMAT_F16;
   case HK_G17P_COMP_SRC_COPY_R32:
   case HK_G17P_COMP_SRC_COPY_R32G32:
   case HK_G17P_COMP_SRC_COPY_R32G32B32A32:
      return (enum pipe_format)AIL_ISA_FORMAT_I32;
   default:
      UNREACHABLE("invalid G17P block copy mode");
   }
}

static void
hk_g17p_emit_block_copy_store(nir_builder *b,
                              enum hk_g17p_comp_src_copy_mode dst_mode,
                              nir_def *val, nir_def *coord16)
{
   nir_def *sample1 = nir_imm_intN_t(b, 1, 16);
   switch (dst_mode) {
   case HK_G17P_COMP_SRC_COPY_R8:
      nir_store_local_pixel_agx(b, nir_u2u16(b, nir_channel(b, val, 0)),
                                sample1, coord16, .base = 0, .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I8,
                                .explicit_coord = true);
      break;
   case HK_G17P_COMP_SRC_COPY_R8G8: {
      nir_def *w = nir_ior(
         b, nir_iand_imm(b, nir_channel(b, val, 0), 0xff),
         nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, val, 1), 0xff), 8));
      nir_store_local_pixel_agx(b, w, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   }
   case HK_G17P_COMP_SRC_COPY_R8G8B8A8: {
      nir_def *b0 = nir_iand_imm(b, nir_channel(b, val, 0), 0xff);
      nir_def *b1 =
         nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, val, 1), 0xff), 8);
      nir_def *b2 =
         nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, val, 2), 0xff), 16);
      nir_def *b3 =
         nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, val, 3), 0xff), 24);
      nir_def *w = nir_ior(b, nir_ior(b, b0, b1), nir_ior(b, b2, b3));
      nir_store_local_pixel_agx(b, w, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   }
   case HK_G17P_COMP_SRC_COPY_R16: {
      nir_def *w = nir_u2u32(b, nir_u2u16(b, nir_channel(b, val, 0)));
      nir_store_local_pixel_agx(b, w, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   }
   case HK_G17P_COMP_SRC_COPY_R16G16: {
      nir_def *w = nir_pack_32_2x16_split(
         b, nir_u2u16(b, nir_channel(b, val, 0)),
         nir_u2u16(b, nir_channel(b, val, 1)));
      nir_store_local_pixel_agx(b, w, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   }
   case HK_G17P_COMP_SRC_COPY_R16G16B16A16: {
      nir_def *w0 = nir_pack_32_2x16_split(
         b, nir_u2u16(b, nir_channel(b, val, 0)),
         nir_u2u16(b, nir_channel(b, val, 1)));
      nir_def *w1 = nir_pack_32_2x16_split(
         b, nir_u2u16(b, nir_channel(b, val, 2)),
         nir_u2u16(b, nir_channel(b, val, 3)));
      nir_store_local_pixel_agx(b, w0, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      nir_store_local_pixel_agx(b, w1, sample1, coord16, .base = 4,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   }
   case HK_G17P_COMP_SRC_COPY_R32:
      nir_store_local_pixel_agx(b, nir_channel(b, val, 0), sample1, coord16,
                                .base = 0, .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   case HK_G17P_COMP_SRC_COPY_R32G32:
      for (unsigned w = 0; w < 2; ++w) {
         nir_store_local_pixel_agx(
            b, nir_channel(b, val, w), sample1, coord16, .base = w * 4,
            .write_mask = 0x1, .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
            .explicit_coord = true);
      }
      break;
   case HK_G17P_COMP_SRC_COPY_R32G32B32A32:
      for (unsigned w = 0; w < 4; ++w) {
         nir_store_local_pixel_agx(
            b, nir_channel(b, val, w), sample1, coord16, .base = w * 4,
            .write_mask = 0x1, .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
            .explicit_coord = true);
      }
      break;
   default:
      UNREACHABLE("invalid G17P block copy destination mode");
   }
}

static nir_shader *
build_g17p_block_copy_image_shader(
   const struct hk_g17p_block_copy_image_key *key)
{
   nir_builder build = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "hk-g17p-block-copy-image");
   nir_builder *b = &build;
   b->shader->info.workgroup_size[0] = HK_G17P_BLOCK_MIP_WG;
   b->shader->info.workgroup_size[1] = HK_G17P_BLOCK_MIP_WG;
   b->shader->info.workgroup_size[2] = 1;

   const enum hk_g17p_comp_src_copy_mode src_mode =
      (enum hk_g17p_comp_src_copy_mode)key->src_mode;
   const enum hk_g17p_comp_src_copy_mode dst_mode =
      (enum hk_g17p_comp_src_copy_mode)key->dst_mode;
   uint32_t tile_stride_B = 0;
   ASSERTED const bool mode_ok =
      hk_g17p_block_copy_dst_mode_supported(dst_mode, &tile_stride_B);
   assert(mode_ok);

   const enum pipe_format dst_p_format =
      hk_format_to_pipe_format(hk_agx3_gen10_copy_mode_view_format(dst_mode));
   const enum pipe_format imgwblk_fmt =
      hk_g17p_block_copy_imgwblk_format(dst_mode);

   const enum glsl_sampler_dim src_dim =
      key->src_is_3d ? GLSL_SAMPLER_DIM_3D : GLSL_SAMPLER_DIM_2D;
   nir_variable *src_tex = nir_variable_create(
      b->shader, nir_var_uniform,
      glsl_sampler_type(src_dim, false, false, GLSL_TYPE_UINT), "source");
   src_tex->data.descriptor_set = 0;
   src_tex->data.binding = 0;

   nir_variable *dst_img = nir_variable_create(
      b->shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT), "dest");
   dst_img->data.descriptor_set = 0;
   dst_img->data.binding = 1;
   dst_img->data.image.format = dst_p_format;
   dst_img->data.access = ACCESS_NON_READABLE;

   nir_def *lid = nir_trim_vector(b, nir_load_local_invocation_id(b), 2);
   nir_def *lid_x = nir_channel(b, lid, 0);
   nir_def *lid_y = nir_channel(b, lid, 1);
   nir_def *wg = nir_trim_vector(b, nir_load_workgroup_id(b), 2);
   nir_def *tile_x = nir_ishl_imm(b, nir_channel(b, wg, 0), 5);
   nir_def *tile_y = nir_ishl_imm(b, nir_channel(b, wg, 1), 5);

   nir_def *src_x0 = g17p_block_copy_push(b, src_x0);
   nir_def *src_y0 = g17p_block_copy_push(b, src_y0);
   nir_def *src_z = key->src_is_3d ? g17p_block_copy_push(b, src_z) : NULL;
   nir_def *max_x = key->exact_tile
                       ? NULL
                       : nir_iadd_imm(b, g17p_block_copy_push(b, width), -1);
   nir_def *max_y = key->exact_tile
                       ? NULL
                       : nir_iadd_imm(b, g17p_block_copy_push(b, height), -1);
   nir_def *zero = nir_imm_int(b, 0);

   /* Issue all four texture fetches before the first imageblock store to hide
    * texture latency across the 32x32 tile. */
   nir_def *texels[4];
   nir_def *coords[4];
   unsigned idx = 0;
   for (unsigned oy = 0; oy < HK_G17P_BLOCK_MIP_TILE;
        oy += HK_G17P_BLOCK_MIP_WG) {
      nir_def *ly = nir_iadd_imm(b, lid_y, oy);
      nir_def *dy = nir_iadd(b, tile_y, ly);
      if (!key->exact_tile)
         dy = nir_umin(b, dy, max_y);
      nir_def *sy = nir_iadd(b, src_y0, dy);

      for (unsigned ox = 0; ox < HK_G17P_BLOCK_MIP_TILE;
           ox += HK_G17P_BLOCK_MIP_WG) {
         nir_def *lx = nir_iadd_imm(b, lid_x, ox);
         nir_def *dx = nir_iadd(b, tile_x, lx);
         if (!key->exact_tile)
            dx = nir_umin(b, dx, max_x);
         nir_def *sx = nir_iadd(b, src_x0, dx);

         nir_def *tcoord =
            key->src_is_3d ? nir_vec3(b, sx, sy, src_z) : nir_vec2(b, sx, sy);
         texels[idx] = nir_txf(
            b, tcoord, .texture_deref = nir_build_deref_var(b, src_tex));
         nir_def_as_tex(texels[idx])->backend_flags = AGX_TEXTURE_FLAG_NO_CLAMP;
         coords[idx] = nir_u2u16(b, nir_vec2(b, lx, ly));
         ++idx;
      }
   }

   for (unsigned i = 0; i < 4; ++i) {
      nir_def *val =
         hk_agx3_gen10_copy_repack(b, src_mode, dst_mode, texels[i], zero);
      hk_g17p_emit_block_copy_store(b, dst_mode, val, coords[i]);
   }

   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP);

   nir_push_if(b, nir_ieq_imm(b, nir_ior(b, lid_x, lid_y), 0));
   {
      nir_def *origin = nir_vec2(
         b, nir_iadd(b, g17p_block_copy_push(b, dst_x0), tile_x),
         nir_iadd(b, g17p_block_copy_push(b, dst_y0), tile_y));
      nir_image_deref_store_block_agx(
         b, &nir_build_deref_var(b, dst_img)->def, nir_imm_int(b, 0), origin,
         .format = imgwblk_fmt, .image_dim = GLSL_SAMPLER_DIM_2D,
         .image_array = false, .explicit_coord = true);
   }
   nir_pop_if(b, NULL);

   b->shader->info.cs.image_block_size_per_thread_agx = tile_stride_B;
   return b->shader;
}

#undef g17p_block_copy_push

static VkResult
hk_g17p_block_copy_image_pipeline(
   struct hk_device *dev, const struct hk_g17p_block_copy_image_key *key,
   VkPipelineLayout *layout_out, VkPipeline *pipeline_out)
{
   const VkDescriptorSetLayoutBinding bindings[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   };
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(struct hk_g17p_block_copy_image_push),
   };
   static const char layout_key[] = "hk-g17p-block-copy-image-layout";

   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, &set_info, &push_range, layout_key,
      sizeof(layout_key), layout_out);
   if (unlikely(result != VK_SUCCESS))
      return result;

   VkPipeline cached = vk_meta_lookup_pipeline(&dev->meta, key, sizeof(*key));
   if (cached != VK_NULL_HANDLE) {
      *pipeline_out = cached;
      return VK_SUCCESS;
   }

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_g17p_block_copy_image_shader(key),
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_info,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *layout_out,
   };

   result = vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &info, key,
                                            sizeof(*key), pipeline_out);
   ralloc_free(nir_info.nir);
   return result;
}

static bool
hk_g17p_block_copy_image_supported(const struct hk_device *dev,
                                   const struct hk_image *src,
                                   const struct hk_image *dst,
                                   const VkCopyImageInfo2 *info)
{
   const bool src_is_3d = src->vk.image_type == VK_IMAGE_TYPE_3D;
   if (!agx_chip_native_agx3(dev->dev.chip) || info->regionCount == 0 ||
       info->regionCount > 256 ||
       src->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       dst->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       src->plane_count != 1 || dst->plane_count != 1 ||
       src->planes[0].sparse_map || dst->planes[0].sparse_map ||
       (src->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) ||
       (dst->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) ||
       (dst->g17p_storage_decomp &&
        p_atomic_read(&dst->g17p_storage_demoted)) ||
       (src->vk.image_type != VK_IMAGE_TYPE_2D && !src_is_3d) ||
       dst->vk.image_type != VK_IMAGE_TYPE_2D ||
       !hk_g17p_transfer_src_layout_supported(info->srcImageLayout) ||
       !hk_g17p_transfer_dst_layout_supported(info->dstImageLayout))
      return false;

   const struct ail_layout *src_layout = &src->planes[0].layout;
   const struct ail_layout *dst_layout = &dst->planes[0].layout;
   if (dst_layout->tiling != AIL_TILING_GPU || !dst_layout->compressed ||
       dst_layout->policy == AIL_LAYOUT_POLICY_M5)
      return false;

   if (src_layout->tiling == AIL_TILING_LINEAR) {
      const uint32_t lin_stride = ail_get_linear_stride_B(src_layout, 0);
      if (src_is_3d || src_layout->compressed || src_layout->levels != 1 ||
          lin_stride < 16u || (lin_stride & 0xfu) != 0 ||
          ((lin_stride - 16u) >> 4) > 0xffffu)
         return false;
   } else if (src_layout->tiling != AIL_TILING_GPU) {
      return false;
   }

   if (vk_format_is_depth_or_stencil(src->vk.format) ||
       vk_format_is_depth_or_stencil(dst->vk.format) ||
       vk_format_is_block_compressed(src->vk.format) ||
       vk_format_is_block_compressed(dst->vk.format) ||
       vk_format_get_blockwidth(src->vk.format) != 1 ||
       vk_format_get_blockheight(src->vk.format) != 1 ||
       vk_format_get_blockwidth(dst->vk.format) != 1 ||
       vk_format_get_blockheight(dst->vk.format) != 1)
      return false;

   enum hk_g17p_comp_src_copy_mode src_mode, dst_mode;
   VkFormat src_view_fmt, dst_view_fmt;
   uint32_t src_block_B, dst_block_B, tile_stride_B;
   if (!hk_g17p_comp_src_copy_format(src->vk.format, &src_mode, &src_view_fmt,
                                     &src_block_B) ||
       !hk_g17p_comp_src_copy_format(dst->vk.format, &dst_mode, &dst_view_fmt,
                                     &dst_block_B) ||
       src_block_B != dst_block_B ||
       !hk_g17p_block_copy_dst_mode_supported(dst_mode, &tile_stride_B) ||
       ail_get_blocksize_B(src_layout) != src_block_B ||
       ail_get_blocksize_B(dst_layout) != dst_block_B ||
       !ail_is_view_compatible(src_layout,
                               hk_format_to_pipe_format(src_view_fmt)) ||
       !ail_is_view_compatible(dst_layout,
                               hk_format_to_pipe_format(dst_view_fmt)))
      return false;

   const uint64_t src_base = hk_image_base_address(src, 0);
   const uint64_t dst_base = hk_image_base_address(dst, 0);
   if (!src_base || !dst_base || (src_base & 0xfu) != 0 ||
       (src_layout->compressed &&
        ((src_base + src_layout->metadata_offset_B) & 0xfu) != 0) ||
       (dst_base & 0xfu) != 0 ||
       ((dst_base + dst_layout->metadata_offset_B) & 0xfu) != 0 ||
       __atomic_load_n(&src->has_va_alias, __ATOMIC_SEQ_CST) != 0 ||
       __atomic_load_n(&dst->has_va_alias, __ATOMIC_SEQ_CST) != 0)
      return false;
   if (src != dst && hk_g17p_va_ranges_overlap(src_base, src_layout->size_B,
                                               dst_base, dst_layout->size_B))
      return false;

   const uint32_t max_gx =
      dev->vk.physical->properties.maxComputeWorkGroupCount[0];
   const uint32_t max_gy =
      dev->vk.physical->properties.maxComputeWorkGroupCount[1];
   if (!max_gx || !max_gy)
      return false;

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageCopy2 *region = &info->pRegions[r];
      if (region->srcSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          region->dstSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          region->srcSubresource.mipLevel >= src->vk.mip_levels ||
          region->dstSubresource.mipLevel >= dst->vk.mip_levels)
         return false;

      const uint32_t src_level = region->srcSubresource.mipLevel;
      const uint32_t dst_level = region->dstSubresource.mipLevel;
      if (!ail_is_level_logically_compressed(dst_layout, dst_level))
         return false;

      struct hk_g17p_image_copy_element_plan plan;
      if (!hk_g17p_image_copy_element_plan(src->vk.format, dst->vk.format,
                                           region, &plan))
         return false;

      uint32_t storage_B;
      if (!hk_g17p_image_copy_storage_block(
             plan.block_size_B, ail_get_blocksize_B(src_layout),
             ail_get_blocksize_B(dst_layout), &storage_B) ||
          storage_B != src_block_B)
         return false;

      const uint32_t src_mip_w = u_minify(src_layout->width_px, src_level);
      const uint32_t src_mip_h = u_minify(src_layout->height_px, src_level);
      const uint32_t dst_mip_w = u_minify(dst_layout->width_px, dst_level);
      const uint32_t dst_mip_h = u_minify(dst_layout->height_px, dst_level);
      if (plan.src_x_el > src_mip_w ||
          plan.width_el > src_mip_w - plan.src_x_el ||
          plan.src_y_el > src_mip_h ||
          plan.height_el > src_mip_h - plan.src_y_el ||
          !hk_g17p_block_upload_region_aligned(
             dst_mip_w, dst_mip_h, (int32_t)plan.dst_x_el,
             (int32_t)plan.dst_y_el, plan.width_el, plan.height_el))
         return false;

      if (DIV_ROUND_UP(plan.width_el, HK_G17P_BLOCK_MIP_TILE) > max_gx ||
          DIV_ROUND_UP(plan.height_el, HK_G17P_BLOCK_MIP_TILE) > max_gy)
         return false;

      const uint32_t src_slices =
         src_is_3d ? region->extent.depth
                   : vk_image_subresource_layer_count(&src->vk,
                                                      &region->srcSubresource);
      const uint32_t dst_slices =
         vk_image_subresource_layer_count(&dst->vk, &region->dstSubresource);
      VkImageCopy2 last;
      if (!src_slices || src_slices != dst_slices ||
          !hk_g17p_image_copy_slice(dev->dev.chip, src->vk.image_type,
                                    dst->vk.image_type, src_slices, dst_slices,
                                    region, src_slices - 1, &last))
         return false;

      const uint32_t src_first =
         src_is_3d ? (uint32_t)region->srcOffset.z
                   : region->srcSubresource.baseArrayLayer;
      const uint32_t dst_first = region->dstSubresource.baseArrayLayer;
      const uint32_t src_max_slices =
         src_is_3d ? u_minify(src->vk.extent.depth, src_level)
                   : src->vk.array_layers;
      if (src_first > src_max_slices || src_slices > src_max_slices - src_first ||
          dst_first > dst->vk.array_layers ||
          dst_slices > dst->vk.array_layers - dst_first)
         return false;

      if ((src_first > 0 || src_slices > 1) && !src_is_3d &&
          (!src_layout->layer_stride_B ||
           (src_layout->layer_stride_B & 0xfu) != 0 ||
           (src_layout->compressed &&
            (!src_layout->compression_layer_stride_B ||
             (src_layout->compression_layer_stride_B & 0xfu) != 0))))
         return false;
      if ((dst_first > 0 || dst_slices > 1) &&
          (!dst_layout->layer_stride_B ||
           (dst_layout->layer_stride_B & 0xfu) != 0 ||
           !dst_layout->compression_layer_stride_B ||
           (dst_layout->compression_layer_stride_B & 0xfu) != 0))
         return false;

      if (src == dst) {
         for (uint32_t s = 0; s < info->regionCount; ++s) {
            const VkImageCopy2 *sr = &info->pRegions[s];
            if (sr->srcSubresource.mipLevel != dst_level)
               continue;
            const uint32_t sr_first = sr->srcSubresource.baseArrayLayer;
            const uint32_t sr_slices =
               vk_image_subresource_layer_count(&src->vk, &sr->srcSubresource);
            if (sr_first < dst_first + dst_slices &&
                dst_first < sr_first + sr_slices)
               return false;
         }
      }

      const struct hk_g17p_block_tile_rect cur_rect = {
         .level = dst_level,
         .base_layer = dst_first,
         .layer_count = dst_slices,
         .x0 = plan.dst_x_el,
         .y0 = plan.dst_y_el,
         .width = plan.width_el,
         .height = plan.height_el,
      };
      for (uint32_t p = 0; p < r; ++p) {
         const VkImageCopy2 *pr = &info->pRegions[p];
         const struct hk_g17p_block_tile_rect prev_rect = {
            .level = pr->dstSubresource.mipLevel,
            .base_layer = pr->dstSubresource.baseArrayLayer,
            .layer_count = vk_image_subresource_layer_count(
               &dst->vk, &pr->dstSubresource),
            .x0 = (uint32_t)pr->dstOffset.x,
            .y0 = (uint32_t)pr->dstOffset.y,
            .width = pr->extent.width,
            .height = pr->extent.height,
         };
         if (hk_g17p_block_tile_rects_overlap(&cur_rect, &prev_rect))
            return false;
      }
   }

   return true;
}

static void
hk_g17p_block_copy_image(struct hk_cmd_buffer *cmd, struct hk_image *src,
                         struct hk_image *dst, const VkCopyImageInfo2 *info)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkCommandBuffer handle = vk_command_buffer_to_handle(&cmd->vk);
   const struct ail_layout *src_layout = &src->planes[0].layout;
   const struct ail_layout *dst_layout = &dst->planes[0].layout;
   const bool src_is_3d = src->vk.image_type == VK_IMAGE_TYPE_3D;

   enum hk_g17p_comp_src_copy_mode src_mode, dst_mode;
   VkFormat src_view_fmt, dst_view_fmt;
   uint32_t src_block_B, dst_block_B;
   ASSERTED const bool src_ok = hk_g17p_comp_src_copy_format(
      src->vk.format, &src_mode, &src_view_fmt, &src_block_B);
   ASSERTED const bool dst_ok = hk_g17p_comp_src_copy_format(
      dst->vk.format, &dst_mode, &dst_view_fmt, &dst_block_B);
   assert(src_ok && dst_ok && src_block_B == dst_block_B);

   const uint64_t src_base = hk_image_base_address(src, 0);
   const uint64_t dst_base = hk_image_base_address(dst, 0);
   VkPipeline bound_pipeline = VK_NULL_HANDLE;
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkImageView cached_src_3d_view = VK_NULL_HANDLE;
   uint32_t cached_src_3d_level = UINT32_MAX;

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageCopy2 *region = &info->pRegions[r];
      const uint32_t src_level = region->srcSubresource.mipLevel;
      const uint32_t dst_level = region->dstSubresource.mipLevel;
      struct hk_g17p_image_copy_element_plan plan;
      ASSERTED const bool planned = hk_g17p_image_copy_element_plan(
         src->vk.format, dst->vk.format, region, &plan);
      assert(planned);

      const bool exact_tile =
         (plan.width_el & 31u) == 0 && (plan.height_el & 31u) == 0;
      const struct hk_g17p_block_copy_image_key key = {
         .key_type = HK_META_OBJECT_KEY_G17P_BLOCK_COPY_IMAGE,
         .src_mode = (uint8_t)src_mode,
         .dst_mode = (uint8_t)dst_mode,
         .src_is_3d = src_is_3d,
         .exact_tile = exact_tile,
      };
      VkPipeline pipeline;
      VkResult result =
         hk_g17p_block_copy_image_pipeline(dev, &key, &layout, &pipeline);
      if (unlikely(result != VK_SUCCESS)) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return;
      }
      if (pipeline != bound_pipeline) {
         disp->CmdBindPipeline(handle, VK_PIPELINE_BIND_POINT_COMPUTE,
                               pipeline);
         bound_pipeline = pipeline;
      }

      const uint32_t slices =
         src_is_3d ? region->extent.depth
                   : vk_image_subresource_layer_count(&src->vk,
                                                      &region->srcSubresource);
      const uint32_t src_first =
         src_is_3d ? (uint32_t)region->srcOffset.z
                   : region->srcSubresource.baseArrayLayer;
      const uint32_t dst_first = region->dstSubresource.baseArrayLayer;

      if (src_is_3d && src_level != cached_src_3d_level) {
         const VkImageViewUsageCreateInfo src_view_usage = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
         };
         const VkImageViewCreateInfo src_view_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
            .pNext = &src_view_usage,
            .image = hk_image_to_handle(src),
            .viewType = VK_IMAGE_VIEW_TYPE_3D,
            .format = src_view_fmt,
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .baseMipLevel = src_level,
               .levelCount = 1,
               .baseArrayLayer = 0,
               .layerCount = 1,
            },
         };
         result = vk_meta_create_image_view(&cmd->vk, &dev->meta,
                                            &src_view_info,
                                            &cached_src_3d_view);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }
         cached_src_3d_level = src_level;
      }

      const uint32_t gx = DIV_ROUND_UP(plan.width_el, HK_G17P_BLOCK_MIP_TILE);
      const uint32_t gy = DIV_ROUND_UP(plan.height_el, HK_G17P_BLOCK_MIP_TILE);

      for (uint32_t s = 0; s < slices; ++s) {
         const uint32_t src_slice = src_first + s;
         const uint32_t dst_slice = dst_first + s;

         VkImageView src_view = cached_src_3d_view;
         if (!src_is_3d) {
            const VkImageViewUsageCreateInfo src_view_usage = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
               .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
            };
            const VkImageViewCreateInfo src_view_info = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
               .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
               .pNext = &src_view_usage,
               .image = hk_image_to_handle(src),
               .viewType = VK_IMAGE_VIEW_TYPE_2D,
               .format = src_view_fmt,
               .subresourceRange = {
                  .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                  .baseMipLevel = src_level,
                  .levelCount = 1,
                  .baseArrayLayer = src_slice,
                  .layerCount = 1,
               },
            };
            result = vk_meta_create_image_view(&cmd->vk, &dev->meta,
                                               &src_view_info, &src_view);
            if (unlikely(result != VK_SUCCESS)) {
               vk_command_buffer_set_error(&cmd->vk, result);
               return;
            }
         }

         VkImageView dst_view;
         const VkImageViewUsageCreateInfo dst_view_usage = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            .usage = VK_IMAGE_USAGE_STORAGE_BIT,
         };
         const VkImageViewCreateInfo dst_view_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
            .pNext = &dst_view_usage,
            .image = hk_image_to_handle(dst),
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = dst_view_fmt,
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .baseMipLevel = dst_level,
               .levelCount = 1,
               .baseArrayLayer = dst_slice,
               .layerCount = 1,
            },
         };
         result = vk_meta_create_image_view(&cmd->vk, &dev->meta,
                                            &dst_view_info, &dst_view);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }

         const VkDescriptorImageInfo src_info = {
            .imageLayout = info->srcImageLayout,
            .imageView = src_view,
         };
         const VkDescriptorImageInfo dst_info = {
            .imageLayout = info->dstImageLayout,
            .imageView = dst_view,
         };
         const VkWriteDescriptorSet writes[2] = {
            {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstBinding = 0,
               .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
               .descriptorCount = 1,
               .pImageInfo = &src_info,
            },
            {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstBinding = 1,
               .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
               .descriptorCount = 1,
               .pImageInfo = &dst_info,
            },
         };
         disp->CmdPushDescriptorSetKHR(handle, VK_PIPELINE_BIND_POINT_COMPUTE,
                                       layout, 0, ARRAY_SIZE(writes), writes);
         if (vk_command_buffer_has_error(&cmd->vk))
            return;

         const struct hk_g17p_block_copy_image_push push = {
            .src_x0 = plan.src_x_el,
            .src_y0 = plan.src_y_el,
            .src_z = src_is_3d ? src_slice : 0,
            .dst_x0 = plan.dst_x_el,
            .dst_y0 = plan.dst_y_el,
            .width = plan.width_el,
            .height = plan.height_el,
         };
         disp->CmdPushConstants(handle, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                sizeof(push), &push);

         hk_meta_reserve_compute_attachment_pair(cmd, src_base,
                                                 src_layout->size_B, dst_base,
                                                 dst_layout->size_B);
         disp->CmdDispatch(handle, gx, gy, 1);
         if (vk_command_buffer_has_error(&cmd->vk))
            return;
         hk_meta_record_compute_attachment_pair(cmd, src_base,
                                                src_layout->size_B, dst_base,
                                                dst_layout->size_B);
         if (dst->g17p_storage_decomp) {
            hk_g17p_storage_cmd_mark_dirty(cmd, dst, dst_level, 1, dst_slice,
                                           1);
         }
      }
   }
}

static inline bool
hk_m5_is_compressed_r11(const struct hk_image *image)
{
   return image->vk.format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
          image->plane_count == 1 &&
          image->planes[0].layout.compressed &&
          image->planes[0].layout.tiling == AIL_TILING_GPU;
}

/*
 * Bit-exact transfer path for M5 compressed B10G11R11_UFLOAT_PACK32 images.
 *
 * The M5 texture unit decodes AGX_CHANNELS_R11G11B10 to float and canonicalizes
 * every NaN payload, while rejecting R32_UINT aliases of compressed tiles.
 * Preserve arbitrary 32-bit patterns (including all non-canonical NaN payloads)
 * across every Vulkan copy without disabling compression on render/storage
 * passes:
 *  - Writes into compressed B10G11R11 (CopyBufferToImage, CopyImage) reset
 *    compression metadata to uncompressed on fully covered 16x16 tiles (and
 *    decompress in place via libagx_agx3_decompress only on touched partial
 *    boundary tiles, leaving untouched tiles compressed and skipping tiles
 *    that are already uncompressed) and then store raw 32-bit words directly
 *    into the GPU-tiled body. On M5 both sample a tile before they write its
 *    metadata: fragment shaders could go on using the old one otherwise
 *    (agx_chip_raw_metadata_writes_stale()).
 *  - Reads from compressed B10G11R11 (CopyImageToBuffer, CopyImage) stay
 *    strictly read-only: each tile inspects its 64-bit metadata word and loads
 *    raw 32-bit words from the packed body for uncompressed 8x4 subtiles.
 *    Compressed subtiles go through a texture fetch and NaN-preserving
 *    R11G11B10 float16 bit-packing.
 */
enum hk_m5_r11_copy_src_mode {
   HK_M5_R11_COPY_SRC_HYBRID = 0,
   HK_M5_R11_COPY_SRC_RAW32 = 1,
   HK_M5_R11_COPY_SRC_RGBA8_UINT = 2,
   HK_M5_R11_COPY_SRC_R10G10B10A2_UINT = 3,
   HK_M5_R11_COPY_SRC_R16G16_UINT = 4,
   HK_M5_R11_COPY_SRC_R32_UINT = 5,
};

struct hk_m5_r11_copy_key {
   enum hk_meta_object_key_type key_type;
   uint8_t src_mode;
   bool src_is_3d;
   bool src_tiled;
   bool dst_tiled;
   bool tile_quad;
   uint8_t pad[3];
};

struct hk_m5_r11_copy_push {
   uint64_t dst_addr;
   uint64_t src_body;
   uint64_t src_meta;
   uint64_t dst_layer_stride_B;
   uint64_t src_body_layer_stride_B;
   uint64_t src_meta_layer_stride_B;
   uint32_t width;
   uint32_t height;
   uint32_t src_x0;
   uint32_t src_y0;
   uint32_t dst_x0;
   uint32_t dst_y0;
   uint32_t src_pitch_or_tpr;
   uint32_t dst_pitch_or_tpr;
   uint32_t src_tile_w_log2;
   uint32_t src_tile_h_log2;
   uint32_t dst_tile_w_log2;
   uint32_t dst_tile_h_log2;
   uint32_t meta_intl_bits;
   uint32_t meta_major_x;
   uint32_t src_layer;
   uint32_t pad;
};
static_assert(sizeof(struct hk_m5_r11_copy_push) <= HK_MAX_PUSH_SIZE,
              "M5 R11 copy push constants must fit within HK_MAX_PUSH_SIZE");

#define r11_copy_push(b, field)                                                \
   nir_load_push_constant(                                                     \
      b, 1, sizeof(((struct hk_m5_r11_copy_push *)0)->field) * 8,              \
      nir_imm_int(b, offsetof(struct hk_m5_r11_copy_push, field)))

static nir_def *
hk_m5_pack_r11g11b10_txf(nir_builder *b, nir_def *color)
{
   /* An R11G11B10_FLOAT texture fetch returns non-negative values that are
    * exact in fp16 (zero low 4/5 mantissa bits) or canonical qNaN (0x7fc00000
    * -> 0x7e00 -> 0x7e0 / 0x3f0). Dropping the sign and low mantissa bits of
    * fp16 is exact for every representable value, including subnormals, +inf,
    * and NaN. */
   nir_def *h = nir_f2f16(b, color);
   nir_def *r = nir_iand_imm(
      b, nir_ushr_imm(b, nir_u2u32(b, nir_channel(b, h, 0)), 4), 0x7ff);
   nir_def *g = nir_iand_imm(
      b, nir_ushr_imm(b, nir_u2u32(b, nir_channel(b, h, 1)), 4), 0x7ff);
   nir_def *bl = nir_iand_imm(
      b, nir_ushr_imm(b, nir_u2u32(b, nir_channel(b, h, 2)), 5), 0x3ff);
   return nir_ior(
      b, r, nir_ior(b, nir_ishl_imm(b, g, 11), nir_ishl_imm(b, bl, 22)));
}

static nir_def *
hk_m5_r11_meta_index(nir_builder *b, nir_def *tx, nir_def *ty)
{
   nir_def *bits = r11_copy_push(b, meta_intl_bits);
   nir_def *mask = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), bits), -1);
   nir_def *major =
      nir_bcsel(b, nir_ine_imm(b, r11_copy_push(b, meta_major_x), 0), tx, ty);
   return nir_iadd(
      b,
      nir_ior(b, hk_nir_spread_bits(b, nir_iand(b, tx, mask)),
              nir_ishl_imm(b, hk_nir_spread_bits(b, nir_iand(b, ty, mask)), 1)),
      nir_ishl(b, nir_iand(b, major, nir_inot(b, mask)), bits));
}

static nir_def *
hk_m5_r11_subtile_offset_B(nir_builder *b, nir_def *meta_lo, nir_def *meta_hi,
                           nir_def *subtile_idx)
{
   nir_def *offset_B = nir_imm_int(b, 0);
   for (unsigned j = 0; j < 7; ++j) {
      nir_def *word = j < 4 ? meta_lo : meta_hi;
      nir_def *mode =
         nir_iand_imm(b, nir_ushr_imm(b, word, 8 * (j & 3)), 0xff);
      nir_def *size_B =
         nir_iadd(b, mode, nir_b2i32(b, nir_ine_imm(b, mode, 0)));
      offset_B = nir_iadd(
         b, offset_B,
         nir_bcsel(b, nir_ult(b, nir_imm_int(b, j), subtile_idx), size_B,
                   nir_imm_int(b, 0)));
   }
   return offset_B;
}

static nir_def *
hk_m5_r11_quad_txf_pack(nir_builder *b, nir_variable *texture, nir_def *sx0,
                        nir_def *sy0, nir_def *sx1, nir_def *sy1, nir_def *z)
{
   nir_def *coords[4] = {
      nir_vec3(b, sx0, sy0, z),
      nir_vec3(b, sx1, sy0, z),
      nir_vec3(b, sx0, sy1, z),
      nir_vec3(b, sx1, sy1, z),
   };
   nir_def *vals[4];
   for (unsigned i = 0; i < 4; ++i) {
      vals[i] = nir_txf(b, coords[i],
                        .texture_deref = nir_build_deref_var(b, texture));
      nir_def_as_tex(vals[i])->backend_flags = AGX_TEXTURE_FLAG_NO_CLAMP;
   }
   nir_def *packed[4];
   for (unsigned i = 0; i < 4; ++i)
      packed[i] = hk_m5_pack_r11g11b10_txf(b, vals[i]);
   return nir_vec(b, packed, 4);
}

static nir_def *
hk_m5_r11_load_unaligned_quad(nir_builder *b, nir_def *addr,
                              nir_def *subtile_offset_B)
{
   nir_def *aligned =
      nir_ieq_imm(b, nir_iand_imm(b, subtile_offset_B, 3), 0);
   nir_def *q_aligned = NULL, *q_unaligned = NULL;
   nir_push_if(b, aligned);
   {
      q_aligned = nir_load_global(
         b, 4, 32, addr, .align_mul = 4,
         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
   }
   nir_push_else(b, NULL);
   {
      nir_def *words[4];
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *raw = nir_load_global(
            b, 4, 8, nir_iadd_imm(b, addr, i * 4), .align_mul = 1,
            .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
         words[i] = nir_pack_32_4x8(b, raw);
      }
      q_unaligned = nir_vec(b, words, 4);
   }
   nir_pop_if(b, NULL);
   return nir_if_phi(b, q_aligned, q_unaligned);
}

static nir_def *
hk_m5_r11_spread_bits4(nir_builder *b, nir_def *v)
{
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 2)), 0x33);
   return nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 1)), 0x55);
}

static nir_def *
hk_m5_r11_copy_tile16_addr(nir_builder *b, nir_def *base, nir_def *bx16,
                           nir_def *by16, nir_def *tpr, nir_def *tw_log2,
                           nir_def *th_log2)
{
   nir_def *tw16 = nir_iadd_imm(b, tw_log2, -4);
   nir_def *th16 = nir_iadd_imm(b, th_log2, -4);
   nir_def *tx_mask =
      nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), tw16), -1);
   nir_def *ty_mask =
      nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), th16), -1);
   nir_def *tile =
      nir_iadd(b, nir_imul(b, nir_ushr(b, by16, th16), tpr),
               nir_ushr(b, bx16, tw16));
   nir_def *morton16 = nir_ior(
      b, hk_m5_r11_spread_bits4(b, nir_iand(b, bx16, tx_mask)),
      nir_ishl_imm(b, hk_m5_r11_spread_bits4(b, nir_iand(b, by16, ty_mask)), 1));
   nir_def *elem = nir_ior(
      b, nir_ishl(b, tile, nir_iadd(b, tw_log2, th_log2)),
      nir_ishl_imm(b, morton16, 8));
   return nir_iadd(b, base, nir_ishl_imm(b, nir_u2u64(b, elem), 2));
}

static nir_def *
hk_m5_r11_copy_addr(nir_builder *b, nir_def *base, nir_def *px, nir_def *py,
                    nir_def *pitch_or_tpr, nir_def *tw_log2, nir_def *th_log2,
                    bool tiled)
{
   if (!tiled) {
      nir_def *off = nir_iadd(b, nir_umul_2x32_64(b, py, pitch_or_tpr),
                              nir_ishl_imm(b, nir_u2u64(b, px), 2));
      return nir_iadd(b, base, off);
   }

   nir_def *tx_mask =
      nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), tw_log2), -1);
   nir_def *ty_mask =
      nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), th_log2), -1);
   nir_def *tile =
      nir_iadd(b, nir_imul(b, nir_ushr(b, py, th_log2), pitch_or_tpr),
               nir_ushr(b, px, tw_log2));
   nir_def *morton = nir_ior(
      b, hk_nir_spread_bits(b, nir_iand(b, px, tx_mask)),
      nir_ishl_imm(b, hk_nir_spread_bits(b, nir_iand(b, py, ty_mask)), 1));
   nir_def *elem =
      nir_ior(b, nir_ishl(b, tile, nir_iadd(b, tw_log2, th_log2)), morton);
   return nir_iadd(b, base, nir_ishl_imm(b, nir_u2u64(b, elem), 2));
}

/*
 * Fast 16x16 tile-uniform 2x2-quad copy shader for 16-pixel-aligned GPU-tiled
 * B10G11R11 copies (HYBRID or RAW32). One 64-thread workgroup covers one 16x16
 * tile in Morton quad order (tid == morton(qx, qy) in 0..63), so:
 *  - src/dst tile bases and src metadata are computed/loaded once per 256 px,
 *  - fully uncompressed tiles take a single 128-bit coalesced load+store per
 *    quad with zero metadata-offset arithmetic or texture fetches,
 *  - fully compressed tiles skip subtile-offset calculation uniformly and
 *    batch 4 texture fetches per thread into one 128-bit coalesced store.
 */
static nir_shader *
build_m5_r11_copy_tile_quad_shader(const struct hk_m5_r11_copy_key *key)
{
   assert(key->src_tiled && key->dst_tiled && !key->src_is_3d);
   assert(key->src_mode == HK_M5_R11_COPY_SRC_HYBRID ||
          key->src_mode == HK_M5_R11_COPY_SRC_RAW32);

   nir_builder build = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "hk-m5-r11-copy");
   nir_builder *b = &build;
   b->shader->info.workgroup_size[0] = 64;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;

   nir_variable *texture = NULL;
   if (key->src_mode == HK_M5_R11_COPY_SRC_HYBRID) {
      texture = nir_variable_create(
         b->shader, nir_var_uniform,
         glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, true, GLSL_TYPE_FLOAT),
         "source");
      texture->data.descriptor_set = 0;
      texture->data.binding = 0;
   }

   nir_def *wg = nir_load_workgroup_id(b);
   nir_def *tile_rel_x = nir_ishl_imm(b, nir_channel(b, wg, 0), 4);
   nir_def *tile_rel_y = nir_ishl_imm(b, nir_channel(b, wg, 1), 4);
   nir_def *z = nir_channel(b, wg, 2);
   nir_def *z64 = nir_u2u64(b, z);

   nir_def *width = r11_copy_push(b, width);
   nir_def *height = r11_copy_push(b, height);
   nir_def *src_x0 = r11_copy_push(b, src_x0);
   nir_def *src_y0 = r11_copy_push(b, src_y0);
   nir_def *dst_x0 = r11_copy_push(b, dst_x0);
   nir_def *dst_y0 = r11_copy_push(b, dst_y0);

   nir_def *src_bx = nir_iadd(b, src_x0, tile_rel_x);
   nir_def *src_by = nir_iadd(b, src_y0, tile_rel_y);
   nir_def *dst_bx = nir_iadd(b, dst_x0, tile_rel_x);
   nir_def *dst_by = nir_iadd(b, dst_y0, tile_rel_y);
   nir_def *src_bx16 = nir_ushr_imm(b, src_bx, 4);
   nir_def *src_by16 = nir_ushr_imm(b, src_by, 4);
   nir_def *dst_bx16 = nir_ushr_imm(b, dst_bx, 4);
   nir_def *dst_by16 = nir_ushr_imm(b, dst_by, 4);

   nir_def *dst_layer_base = nir_iadd(
      b, r11_copy_push(b, dst_addr),
      nir_imul(b, z64, r11_copy_push(b, dst_layer_stride_B)));
   nir_def *src_layer_base = nir_iadd(
      b, r11_copy_push(b, src_body),
      nir_imul(b, z64, r11_copy_push(b, src_body_layer_stride_B)));

   nir_def *dst_tile_base = hk_m5_r11_copy_tile16_addr(
      b, dst_layer_base, dst_bx16, dst_by16,
      r11_copy_push(b, dst_pitch_or_tpr), r11_copy_push(b, dst_tile_w_log2),
      r11_copy_push(b, dst_tile_h_log2));
   nir_def *src_tile_base = hk_m5_r11_copy_tile16_addr(
      b, src_layer_base, src_bx16, src_by16,
      r11_copy_push(b, src_pitch_or_tpr), r11_copy_push(b, src_tile_w_log2),
      r11_copy_push(b, src_tile_h_log2));

   nir_def *full_tile =
      nir_iand(b, nir_uge(b, width, nir_iadd_imm(b, tile_rel_x, 16)),
               nir_uge(b, height, nir_iadd_imm(b, tile_rel_y, 16)));

   nir_def *meta_lo = NULL, *meta_hi = NULL, *all_raw = NULL, *no_raw = NULL;
   if (key->src_mode == HK_M5_R11_COPY_SRC_HYBRID) {
      nir_def *meta_idx = hk_m5_r11_meta_index(b, src_bx16, src_by16);
      nir_def *src_meta_base = nir_iadd(
         b, r11_copy_push(b, src_meta),
         nir_imul(b, z64, r11_copy_push(b, src_meta_layer_stride_B)));
      nir_def *meta_word = nir_load_global(
         b, 2, 32,
         nir_iadd(b, src_meta_base, nir_ishl_imm(b, nir_u2u64(b, meta_idx), 3)),
         .align_mul = 8,
         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      meta_lo = nir_channel(b, meta_word, 0);
      meta_hi = nir_channel(b, meta_word, 1);
      all_raw = nir_iand(b, nir_ieq_imm(b, meta_lo, 0x7f7f7f7fu),
                         nir_ieq_imm(b, meta_hi, 0x7f7f7f7fu));
      nir_def *has_high =
         nir_ine_imm(b, nir_iand_imm(b, nir_ior(b, meta_lo, meta_hi),
                                     0x80808080u),
                     0);
      nir_def *any_0x7f = nir_ine_imm(
         b,
         nir_iand_imm(
            b,
            nir_ior(b, nir_iadd_imm(b, meta_lo, 0x01010101u),
                    nir_iadd_imm(b, meta_hi, 0x01010101u)),
            0x80808080u),
         0);
      no_raw = nir_ior(b, has_high, nir_inot(b, any_0x7f));
   }

   nir_def *tid = nir_channel(b, nir_load_local_invocation_id(b), 0);
   nir_def *quad_byte_off = nir_u2u64(b, nir_ishl_imm(b, tid, 4));
   nir_def *dst_quad_addr = nir_iadd(b, dst_tile_base, quad_byte_off);

   nir_def *lx = nir_ior(
      b,
      nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, tid, 1), 1),
              nir_iand_imm(b, tid, 4)),
      nir_iand_imm(b, nir_ushr_imm(b, tid, 1), 8));
   nir_def *ly = nir_ior(
      b,
      nir_ior(b, nir_iand_imm(b, tid, 2),
              nir_iand_imm(b, nir_ushr_imm(b, tid, 1), 4)),
      nir_iand_imm(b, nir_ushr_imm(b, tid, 2), 8));
   nir_def *rel_x = nir_iadd(b, tile_rel_x, lx);
   nir_def *rel_y = nir_iadd(b, tile_rel_y, ly);

   nir_def *active =
      nir_ior(b, full_tile,
              nir_iand(b, nir_ult(b, rel_x, width), nir_ult(b, rel_y, height)));

   nir_push_if(b, active);
   {
      nir_def *quad = NULL;
      if (key->src_mode == HK_M5_R11_COPY_SRC_RAW32) {
         quad = nir_load_global(
            b, 4, 32, nir_iadd(b, src_tile_base, quad_byte_off),
            .align_mul = 16,
            .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      } else {
         nir_def *quad_all_raw = NULL, *quad_non_all_raw = NULL;
         nir_push_if(b, all_raw);
         {
            quad_all_raw = nir_load_global(
               b, 4, 32, nir_iadd(b, src_tile_base, quad_byte_off),
               .align_mul = 16,
               .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
         }
         nir_push_else(b, NULL);
         {
            nir_def *subtile_idx = nir_ushr_imm(b, tid, 3);
            nir_def *modes =
               nir_bcsel(b, nir_ult_imm(b, subtile_idx, 4), meta_lo, meta_hi);
            nir_def *shift =
               nir_ishl_imm(b, nir_iand_imm(b, subtile_idx, 3), 3);
            nir_def *subtile_mode =
               nir_iand_imm(b, nir_ushr(b, modes, shift), 0xff);
            nir_def *is_raw_subtile = nir_iand(
               b, nir_inot(b, no_raw), nir_ieq_imm(b, subtile_mode, 0x7f));
            nir_def *quad_sub_raw = NULL, *quad_sub_comp = NULL;
            nir_push_if(b, is_raw_subtile);
            {
               nir_def *off_B =
                  hk_m5_r11_subtile_offset_B(b, meta_lo, meta_hi, subtile_idx);
               nir_def *intra_off =
                  nir_ishl_imm(b, nir_iand_imm(b, tid, 7), 4);
               nir_def *raw_addr = nir_iadd(
                  b, src_tile_base,
                  nir_u2u64(b, nir_iadd(b, off_B, intra_off)));
               quad_sub_raw =
                  hk_m5_r11_load_unaligned_quad(b, raw_addr, off_B);
            }
            nir_push_else(b, NULL);
            {
               nir_def *sx0 = nir_iadd(b, src_bx, lx);
               nir_def *sy0 = nir_iadd(b, src_by, ly);
               nir_def *max_sx =
                  nir_iadd(b, src_x0, nir_iadd_imm(b, width, -1));
               nir_def *max_sy =
                  nir_iadd(b, src_y0, nir_iadd_imm(b, height, -1));
               nir_def *sx1 = nir_umin(b, nir_iadd_imm(b, sx0, 1), max_sx);
               nir_def *sy1 = nir_umin(b, nir_iadd_imm(b, sy0, 1), max_sy);
               quad_sub_comp =
                  hk_m5_r11_quad_txf_pack(b, texture, sx0, sy0, sx1, sy1, z);
            }
            nir_pop_if(b, NULL);
            quad_non_all_raw = nir_if_phi(b, quad_sub_raw, quad_sub_comp);
         }
         nir_pop_if(b, NULL);
         quad = nir_if_phi(b, quad_all_raw, quad_non_all_raw);
      }

      nir_def *in_x1 = nir_ult(b, nir_iadd_imm(b, rel_x, 1), width);
      nir_def *in_y1 = nir_ult(b, nir_iadd_imm(b, rel_y, 1), height);
      nir_def *full_quad = nir_ior(b, full_tile, nir_iand(b, in_x1, in_y1));
      nir_push_if(b, full_quad);
      {
         nir_store_global(b, quad, dst_quad_addr, .align_mul = 16);
      }
      nir_push_else(b, NULL);
      {
         nir_store_global(b, nir_channel(b, quad, 0), dst_quad_addr,
                          .align_mul = 4);
         nir_push_if(b, in_x1);
         {
            nir_store_global(b, nir_channel(b, quad, 1),
                             nir_iadd_imm(b, dst_quad_addr, 4), .align_mul = 4);
         }
         nir_pop_if(b, NULL);
         nir_push_if(b, in_y1);
         {
            nir_store_global(b, nir_channel(b, quad, 2),
                             nir_iadd_imm(b, dst_quad_addr, 8), .align_mul = 4);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   return b->shader;
}

static nir_shader *
build_m5_r11_copy_shader(const struct hk_m5_r11_copy_key *key)
{
   if (key->tile_quad)
      return build_m5_r11_copy_tile_quad_shader(key);

   nir_builder build = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "hk-m5-r11-copy");
   nir_builder *b = &build;
   b->shader->info.workgroup_size[0] = 8;
   b->shader->info.workgroup_size[1] = 8;
   b->shader->info.workgroup_size[2] = 1;

   nir_variable *texture = NULL;
   if (key->src_mode != HK_M5_R11_COPY_SRC_RAW32) {
      const enum glsl_sampler_dim dim =
         key->src_is_3d ? GLSL_SAMPLER_DIM_3D : GLSL_SAMPLER_DIM_2D;
      const enum glsl_base_type base_type =
         key->src_mode == HK_M5_R11_COPY_SRC_HYBRID ? GLSL_TYPE_FLOAT
                                                    : GLSL_TYPE_UINT;
      texture = nir_variable_create(
         b->shader, nir_var_uniform,
         glsl_sampler_type(dim, false, !key->src_is_3d, base_type), "source");
      texture->data.descriptor_set = 0;
      texture->data.binding = 0;
   }

   nir_def *id = nir_load_global_invocation_id(b, 32);
   nir_def *x = nir_channel(b, id, 0);
   nir_def *y = nir_channel(b, id, 1);
   nir_def *z = nir_channel(b, nir_load_workgroup_id(b), 2);
   nir_def *z64 = nir_u2u64(b, z);
   nir_def *width = r11_copy_push(b, width);
   nir_def *height = r11_copy_push(b, height);

   nir_def *dst_base = nir_iadd(
      b, r11_copy_push(b, dst_addr),
      nir_imul(b, z64, r11_copy_push(b, dst_layer_stride_B)));
   nir_def *src_body_base = nir_iadd(
      b, r11_copy_push(b, src_body),
      nir_imul(b, z64, r11_copy_push(b, src_body_layer_stride_B)));

   nir_push_if(b, nir_iand(b, nir_ult(b, x, width), nir_ult(b, y, height)));
   {
      nir_def *sx = nir_iadd(b, r11_copy_push(b, src_x0), x);
      nir_def *sy = nir_iadd(b, r11_copy_push(b, src_y0), y);
      nir_def *dx = nir_iadd(b, r11_copy_push(b, dst_x0), x);
      nir_def *dy = nir_iadd(b, r11_copy_push(b, dst_y0), y);

      nir_def *word = NULL;
      switch ((enum hk_m5_r11_copy_src_mode)key->src_mode) {
      case HK_M5_R11_COPY_SRC_RAW32: {
         nir_def *src_addr = hk_m5_r11_copy_addr(
            b, src_body_base, sx, sy,
            r11_copy_push(b, src_pitch_or_tpr),
            r11_copy_push(b, src_tile_w_log2),
            r11_copy_push(b, src_tile_h_log2), key->src_tiled);
         word = nir_load_global(b, 1, 32, src_addr, .align_mul = 4,
                                .access = ACCESS_NON_WRITEABLE |
                                          ACCESS_CAN_REORDER);
         break;
      }
      case HK_M5_R11_COPY_SRC_HYBRID: {
         nir_def *meta_idx =
            hk_m5_r11_meta_index(b, nir_ushr_imm(b, sx, 4),
                                 nir_ushr_imm(b, sy, 4));
         nir_def *src_meta_base = nir_iadd(
            b, r11_copy_push(b, src_meta),
            nir_imul(b, z64, r11_copy_push(b, src_meta_layer_stride_B)));
         nir_def *meta_word = nir_load_global(
            b, 2, 32,
            nir_iadd(b, src_meta_base,
                     nir_ishl_imm(b, nir_u2u64(b, meta_idx), 3)),
            .align_mul = 8,
            .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

         nir_def *subtile_offset_B = libagx_r11_raw_subtile_offset_B(
            b, nir_pack_64_2x32(b, meta_word), sx, sy);

         nir_def *word_raw = NULL, *word_comp = NULL;
         nir_push_if(b, nir_ine_imm(b, subtile_offset_B,
                                   AGX3_R11_SUBTILE_NO_RAW));
         {
            nir_def *tile_addr = hk_m5_r11_copy_addr(
               b, src_body_base,
               nir_iand_imm(b, sx, ~15u), nir_iand_imm(b, sy, ~15u),
               r11_copy_push(b, src_pitch_or_tpr),
               r11_copy_push(b, src_tile_w_log2),
               r11_copy_push(b, src_tile_h_log2), true);
            nir_def *intra_px = nir_ior(
               b, hk_nir_spread_bits(b, nir_iand_imm(b, sx, 7)),
               nir_ishl_imm(b, hk_nir_spread_bits(b, nir_iand_imm(b, sy, 3)), 1));
            nir_def *offset_B =
               nir_iadd(b, subtile_offset_B, nir_ishl_imm(b, intra_px, 2));
            nir_def *src_addr = nir_iadd(b, tile_addr, nir_u2u64(b, offset_B));

            /* A packed subtile may start at an unaligned byte offset. */
            nir_def *raw = nir_load_global(
               b, 4, 8, src_addr, .align_mul = 1,
               .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
            word_raw = nir_pack_32_4x8(b, raw);
         }
         nir_push_else(b, NULL);
         {
            nir_def *coord = nir_vec3(
               b, sx, sy,
               key->src_is_3d ? r11_copy_push(b, src_layer) : z);
            nir_def *txf_val =
               nir_txf(b, coord,
                       .texture_deref = nir_build_deref_var(b, texture));
            nir_def_as_tex(txf_val)->backend_flags = AGX_TEXTURE_FLAG_NO_CLAMP;
            word_comp = hk_m5_pack_r11g11b10_txf(b, txf_val);
         }
         nir_pop_if(b, NULL);
         word = nir_if_phi(b, word_raw, word_comp);
         break;
      }
      case HK_M5_R11_COPY_SRC_RGBA8_UINT:
      case HK_M5_R11_COPY_SRC_R10G10B10A2_UINT:
      case HK_M5_R11_COPY_SRC_R16G16_UINT:
      case HK_M5_R11_COPY_SRC_R32_UINT: {
         nir_def *coord = nir_vec3(
            b, sx, sy,
            key->src_is_3d ? r11_copy_push(b, src_layer) : z);
         nir_def *v = nir_txf(b, coord,
                              .texture_deref = nir_build_deref_var(b, texture));
         nir_def_as_tex(v)->backend_flags = AGX_TEXTURE_FLAG_NO_CLAMP;
         if (key->src_mode == HK_M5_R11_COPY_SRC_RGBA8_UINT) {
            word = nir_ior(
               b,
               nir_ior(b, nir_iand_imm(b, nir_channel(b, v, 0), 0xff),
                       nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 1), 0xff),
                                    8)),
               nir_ior(b,
                       nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 2), 0xff),
                                    16),
                       nir_ishl_imm(b, nir_channel(b, v, 3), 24)));
         } else if (key->src_mode == HK_M5_R11_COPY_SRC_R10G10B10A2_UINT) {
            word = nir_ior(
               b,
               nir_ior(b, nir_iand_imm(b, nir_channel(b, v, 0), 0x3ff),
                       nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 1), 0x3ff),
                                    10)),
               nir_ior(b,
                       nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 2), 0x3ff),
                                    20),
                       nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, v, 3), 0x3),
                                    30)));
         } else if (key->src_mode == HK_M5_R11_COPY_SRC_R16G16_UINT) {
            word = nir_ior(b, nir_iand_imm(b, nir_channel(b, v, 0), 0xffff),
                           nir_ishl_imm(b, nir_channel(b, v, 1), 16));
         } else {
            word = nir_channel(b, v, 0);
         }
         break;
      }
      }

      nir_def *dst_addr = hk_m5_r11_copy_addr(
         b, dst_base, dx, dy,
         r11_copy_push(b, dst_pitch_or_tpr),
         r11_copy_push(b, dst_tile_w_log2),
         r11_copy_push(b, dst_tile_h_log2), key->dst_tiled);
      nir_store_global(b, word, dst_addr, .align_mul = 4);
   }
   nir_pop_if(b, NULL);

   return b->shader;
}

static VkResult
hk_m5_r11_copy_pipeline(struct hk_device *dev,
                        const struct hk_m5_r11_copy_key *key,
                        VkPipelineLayout *layout_out,
                        VkPipeline *pipeline_out)
{
   const bool uses_tex = key->src_mode != HK_M5_R11_COPY_SRC_RAW32;
   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo desc_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = uses_tex ? 1 : 0,
      .pBindings = uses_tex ? &binding : NULL,
   };
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(struct hk_m5_r11_copy_push),
   };
   const struct {
      enum hk_meta_object_key_type key_type;
      bool uses_tex;
   } layout_key = {
      .key_type = HK_META_OBJECT_KEY_M5_R11_COPY,
      .uses_tex = uses_tex,
   };

   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, &desc_info, &push_range, &layout_key,
      sizeof(layout_key), layout_out);
   if (unlikely(result != VK_SUCCESS))
      return result;

   *pipeline_out = vk_meta_lookup_pipeline(&dev->meta, key, sizeof(*key));
   if (*pipeline_out != VK_NULL_HANDLE)
      return VK_SUCCESS;

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_m5_r11_copy_shader(key),
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_info,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *layout_out,
   };

   result = vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &info, key,
                                            sizeof(*key), pipeline_out);
   ralloc_free(nir_info.nir);
   return result;
}

static void
hk_m5_r11_compute_barrier(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const VkMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask =
         VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &barrier,
   };
   dev->vk.dispatch_table.CmdPipelineBarrier2(
      vk_command_buffer_to_handle(&cmd->vk), &dep);
}

/* Barrier after an R11 compressed-image metadata reset or decompress launch:
 * - Full-level overwrite (reset_only) writes only metadata while the following
 *   copy writes only the disjoint body: overlap them.
 * - Partial-level decompress has a true WAR/WAW on the body; when the copy
 *   consumes no texture data from that same image/level (same_mem == false),
 *   weak ordering suffices on coherent single-die chips without VA aliasing,
 *   deferring the strong visibility flush to the real barrier or stream end.
 * - Same-image/level, aliased, multi-die, or non-weak chips keep a full flush.
 */
static inline enum agx_barrier
hk_meta_r11_decompress_barrier(struct hk_cmd_buffer *cmd, bool full_level,
                               bool same_mem)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (same_mem || HK_PERF(dev, FULLCDMBARRIER) ||
       !hk_cdm_flush_recorded(dev))
      return AGX_BARRIER_ALL;
   if (full_level)
      return hk_meta_overlap_barrier(dev);
   if (agx_chip_cdm_pure_ssbo_weak(dev->dev.chip) && !hk_cmd_alias_scope(cmd) &&
       !cmd->state.sparse_ro_xfer_write)
      return AGX_BARRIER_NONE;
   return AGX_BARRIER_ALL;
}

static inline bool
hk_m5_r11_slice_ranges_overlap(uint32_t a_level, uint32_t a_first,
                               uint32_t a_count, uint32_t b_level,
                               uint32_t b_first, uint32_t b_count)
{
   if (a_level != b_level || a_count == 0 || b_count == 0)
      return false;
   const uint64_t a_lo = a_first;
   const uint64_t a_hi = a_lo + a_count;
   const uint64_t b_lo = b_first;
   const uint64_t b_hi = b_lo + b_count;
   return MAX2(a_lo, b_lo) < MIN2(a_hi, b_hi);
}

static bool
hk_m5_r11_b2i_region_conflicts(struct hk_cmd_buffer *cmd,
                               const struct hk_image *image,
                               const VkCopyBufferToImageInfo2 *info,
                               uint32_t r)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (hk_cmd_alias_scope(cmd) || cmd->state.sparse_ro_xfer_write ||
       (hk_cdm_opt_img_alias_active(dev) &&
        (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT)))
      return true;

   const bool is_3d = image->vk.image_type == VK_IMAGE_TYPE_3D;
   const VkBufferImageCopy2 *cur = &info->pRegions[r];
   const uint32_t cur_level = cur->imageSubresource.mipLevel;
   const uint32_t cur_first =
      is_3d ? (uint32_t)cur->imageOffset.z
            : cur->imageSubresource.baseArrayLayer;
   const uint32_t cur_count =
      is_3d ? cur->imageExtent.depth
            : vk_image_subresource_layer_count(&image->vk,
                                               &cur->imageSubresource);
   for (uint32_t j = 0; j < r; ++j) {
      const VkBufferImageCopy2 *prev = &info->pRegions[j];
      const uint32_t prev_first =
         is_3d ? (uint32_t)prev->imageOffset.z
               : prev->imageSubresource.baseArrayLayer;
      const uint32_t prev_count =
         is_3d ? prev->imageExtent.depth
               : vk_image_subresource_layer_count(&image->vk,
                                                  &prev->imageSubresource);
      if (hk_m5_r11_slice_ranges_overlap(
             cur_level, cur_first, cur_count, prev->imageSubresource.mipLevel,
             prev_first, prev_count))
         return true;
   }
   return false;
}

/* Prepare only the compression tiles touched by [dst_x0, dst_x0+width) x
 * [dst_y0, dst_y0+height) before raw 32-bit body writes:
 *  - Untouched tiles outside the bounding tile box stay compressed and are
 *    never touched.
 *  - When can_discard_covered is true, interior tiles whose entire in-bounds
 *    area is overwritten only need a metadata reset (1 thread/tile) while
 *    partial boundary strips run in-place decompression (32 threads/tile) to
 *    preserve neighboring pixels.
 *  - All emitted tile rectangles are pairwise disjoint; intermediate launches
 *    overlap and the final launch carries the ordering barrier for the copy.
 */
static bool
hk_m5_r11_prepare_compressed_dst_rect(struct hk_cmd_buffer *cmd,
                                      const struct hk_image *dst,
                                      uint32_t dst_level, uint32_t dst_first,
                                      uint32_t dst_slices, uint32_t dst_x0,
                                      uint32_t dst_y0, uint32_t width,
                                      uint32_t height,
                                      bool can_discard_covered,
                                      bool src_dst_may_overlap)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct ail_layout *layout = (struct ail_layout *)&dst->planes[0].layout;
   const uint32_t mip_w = u_minify(layout->width_px, dst_level);
   const uint32_t mip_h = u_minify(layout->height_px, dst_level);
   if (width == 0 || height == 0 || dst_x0 >= mip_w || dst_y0 >= mip_h)
      return false;

   const uint32_t end_x = dst_x0 + MIN2(width, mip_w - dst_x0);
   const uint32_t end_y = dst_y0 + MIN2(height, mip_h - dst_y0);
   const struct ail_tile mtile = ail_metadata_tile(layout);
   const uint32_t tw = mtile.width_el;
   const uint32_t th = mtile.height_el;
   const uint16_t width_tl = ail_metadata_width_tl(layout, dst_level);
   const uint16_t height_tl = ail_metadata_height_tl(layout, dst_level);
   const uint16_t tx0 = (uint16_t)(dst_x0 / tw);
   const uint16_t ty0 = (uint16_t)(dst_y0 / th);
   const uint16_t tx1 = (uint16_t)MIN2((uint32_t)width_tl, DIV_ROUND_UP(end_x, tw));
   const uint16_t ty1 = (uint16_t)MIN2((uint32_t)height_tl, DIV_ROUND_UP(end_y, th));
   if (tx0 >= tx1 || ty0 >= ty1)
      return false;

   struct hk_m5_r11_prep_op {
      uint16_t x_off;
      uint16_t y_off;
      uint16_t w_tl;
      uint16_t h_tl;
      bool reset_only;
   } ops[5];
   unsigned op_count = 0;

   const uint16_t cov_x0 = (uint16_t)DIV_ROUND_UP(dst_x0, tw);
   const uint16_t cov_x1 =
      (end_x >= mip_w) ? tx1 : (uint16_t)(end_x / tw);
   const uint16_t cov_y0 = (uint16_t)DIV_ROUND_UP(dst_y0, th);
   const uint16_t cov_y1 =
      (end_y >= mip_h) ? ty1 : (uint16_t)(end_y / th);

   if (!can_discard_covered || cov_x0 >= cov_x1 || cov_y0 >= cov_y1) {
      ops[op_count++] = (struct hk_m5_r11_prep_op){
         .x_off = tx0,
         .y_off = ty0,
         .w_tl = (uint16_t)(tx1 - tx0),
         .h_tl = (uint16_t)(ty1 - ty0),
         .reset_only = false,
      };
   } else {
      ops[op_count++] = (struct hk_m5_r11_prep_op){
         .x_off = cov_x0,
         .y_off = cov_y0,
         .w_tl = (uint16_t)(cov_x1 - cov_x0),
         .h_tl = (uint16_t)(cov_y1 - cov_y0),
         .reset_only = true,
      };
      if (ty0 < cov_y0) {
         ops[op_count++] = (struct hk_m5_r11_prep_op){
            .x_off = tx0,
            .y_off = ty0,
            .w_tl = (uint16_t)(tx1 - tx0),
            .h_tl = (uint16_t)(cov_y0 - ty0),
            .reset_only = false,
         };
      }
      if (cov_y1 < ty1) {
         ops[op_count++] = (struct hk_m5_r11_prep_op){
            .x_off = tx0,
            .y_off = cov_y1,
            .w_tl = (uint16_t)(tx1 - tx0),
            .h_tl = (uint16_t)(ty1 - cov_y1),
            .reset_only = false,
         };
      }
      if (tx0 < cov_x0) {
         ops[op_count++] = (struct hk_m5_r11_prep_op){
            .x_off = tx0,
            .y_off = cov_y0,
            .w_tl = (uint16_t)(cov_x0 - tx0),
            .h_tl = (uint16_t)(cov_y1 - cov_y0),
            .reset_only = false,
         };
      }
      if (cov_x1 < tx1) {
         ops[op_count++] = (struct hk_m5_r11_prep_op){
            .x_off = cov_x1,
            .y_off = cov_y0,
            .w_tl = (uint16_t)(tx1 - cov_x1),
            .h_tl = (uint16_t)(cov_y1 - cov_y0),
            .reset_only = false,
         };
      }
   }

   const bool all_tiles_covered = op_count == 1 && ops[0].reset_only;
   const enum agx_barrier inter_barrier = hk_meta_overlap_barrier(dev);
   const bool opt_img_sparse_overlap =
      src_dst_may_overlap ||
      (hk_cdm_opt_img_alias_active(dev) &&
       (dst->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT));
   const enum agx_barrier final_barrier =
      hk_meta_r11_decompress_barrier(cmd, all_tiles_covered,
                                     opt_img_sparse_overlap);
   const uint64_t dst_base = hk_image_base_address(dst, 0);

   for (unsigned i = 0; i < op_count; ++i) {
      const enum agx_barrier barrier =
         (i + 1 < op_count) ? inter_barrier : final_barrier;
      hk_meta_reserve_compute_attachment(cmd, dst_base, layout->size_B);
      if (!hk_agx3_decompress_image_level_rect(
             cmd, dst, 0, dst_level, dst_first, dst_slices, ops[i].x_off,
             ops[i].y_off, ops[i].w_tl, ops[i].h_tl, ops[i].reset_only,
             barrier))
         return false;
      hk_meta_record_compute_attachment(cmd, dst_base, layout->size_B);
   }
   return true;
}

static bool
hk_m5_copy_compressed_r11_buffer_to_image(struct hk_cmd_buffer *cmd,
                                          struct hk_buffer *buffer,
                                          struct hk_image *image,
                                          const VkCopyBufferToImageInfo2 *info)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!hk_m5_is_compressed_r11(image) || info->regionCount == 0 ||
       !hk_g17p_decompress_image_type_supported(image->vk.image_type))
      return false;

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkBufferImageCopy2 *region = &info->pRegions[r];
      uint8_t plane;
      VkFormat format;
      if (!hk_g17p_buffer_upload_plane(
             image, region->imageSubresource.aspectMask, &plane, &format) ||
          plane != 0)
         return false;
      const struct hk_g17p_buffer_to_image_copy copy =
         hk_g17p_buffer_upload_desc(dev, image, info, region, 0, format);
      struct hk_g17p_uncompressed_copy_plan plan;
      if (!hk_g17p_uncompressed_buffer_to_image_copy_plan(
             &copy, region->bufferOffset, buffer->vk.size, &plan) &&
          !hk_g17p_uncompressed_buffer_to_image_copy_plan_unaligned_compat(
             &copy, region->bufferOffset, buffer->vk.size, &plan))
         return false;
   }

   const struct ail_layout *layout = &image->planes[0].layout;
   const uint64_t img_base = hk_image_base_address(image, 0);
   const bool can_discard_covered =
      !(image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_ALIASED_BIT);
   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
   for (uint32_t r = 0; r < info->regionCount; ++r) {
      if (r > 0 && hk_m5_r11_b2i_region_conflicts(cmd, image, info, r)) {
         hk_tiled_upload_pending_drain(cmd);
         hk_m5_r11_compute_barrier(cmd);
      }

      const VkBufferImageCopy2 *region = &info->pRegions[r];
      const uint32_t level = region->imageSubresource.mipLevel;
      const struct hk_g17p_buffer_to_image_copy copy =
         hk_g17p_buffer_upload_desc(dev, image, info, region, 0,
                                    image->vk.format);
      struct hk_g17p_uncompressed_copy_plan plan;
      ASSERTED const bool ok =
         hk_g17p_uncompressed_buffer_to_image_copy_plan(
            &copy, region->bufferOffset, buffer->vk.size, &plan) ||
         hk_g17p_uncompressed_buffer_to_image_copy_plan_unaligned_compat(
            &copy, region->bufferOffset, buffer->vk.size, &plan);
      assert(ok);

      if (ail_is_level_logically_compressed(layout, level)) {
         hk_tiled_upload_pending_drain(cmd);
         if (!hk_m5_r11_prepare_compressed_dst_rect(
                cmd, image, level, plan.first_slice, plan.slice_count,
                plan.base_x_el, plan.base_y_el, plan.width_el, plan.height_el,
                can_discard_covered, false)) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FEATURE_NOT_PRESENT);
            break;
         }
      }

      VkCopyBufferToImageInfo2 one = *info;
      one.regionCount = 1;
      one.pRegions = region;
      hk_meta_reserve_compute_attachment(cmd, img_base, layout->size_B);
      hk_g17p_copy_uncompressed_buffer_to_image(cmd, buffer, image, &one);
      if (vk_command_buffer_has_error(&cmd->vk))
         break;
      hk_meta_record_compute_attachment(cmd, img_base, layout->size_B);
   }
   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
   return true;
}

static bool
hk_m5_copy_compressed_r11_image_to_buffer(struct hk_cmd_buffer *cmd,
                                          struct hk_image *image,
                                          const VkCopyImageToBufferInfo2 *info)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!hk_m5_is_compressed_r11(image) || info->regionCount == 0 ||
       !hk_g17p_decompress_image_type_supported(image->vk.image_type) ||
       !hk_g17p_transfer_src_layout_supported(info->srcImageLayout))
      return false;

   VK_FROM_HANDLE(hk_buffer, buffer, info->dstBuffer);
   const struct ail_layout *layout = &image->planes[0].layout;
   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkBufferImageCopy2 *region = &info->pRegions[r];
      if (region->imageSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT)
         return false;
      const struct hk_g17p_buffer_to_image_copy copy = {
         .chip = dev->dev.chip,
         .plane_format_renderable = true,
         .format = image->vk.format,
         .layout = VK_IMAGE_LAYOUT_GENERAL,
         .image_type = image->vk.image_type,
         .samples = image->vk.samples,
         .plane_count = 1,
         .mip_levels = image->vk.mip_levels,
         .array_layers = image->vk.array_layers,
         .image_extent = {layout->width_px, layout->height_px,
                          image->vk.extent.depth},
         .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
         .mip_level = region->imageSubresource.mipLevel,
         .base_array_layer = region->imageSubresource.baseArrayLayer,
         .layer_count = region->imageSubresource.layerCount,
         .image_offset = region->imageOffset,
         .copy_extent = region->imageExtent,
         .buffer_row_length = region->bufferRowLength,
         .buffer_image_height = region->bufferImageHeight,
      };
      struct hk_g17p_uncompressed_copy_plan plan;
      if (!hk_g17p_uncompressed_buffer_to_image_copy_plan(
             &copy, region->bufferOffset, buffer->vk.size, &plan))
         return false;
   }

   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkCommandBuffer handle = vk_command_buffer_to_handle(&cmd->vk);
   const uint64_t img_base = hk_image_base_address(image, 0);

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkBufferImageCopy2 *region = &info->pRegions[r];
      const uint32_t level = region->imageSubresource.mipLevel;
      const struct hk_g17p_buffer_to_image_copy copy = {
         .chip = dev->dev.chip,
         .plane_format_renderable = true,
         .format = image->vk.format,
         .layout = VK_IMAGE_LAYOUT_GENERAL,
         .image_type = image->vk.image_type,
         .samples = image->vk.samples,
         .plane_count = 1,
         .mip_levels = image->vk.mip_levels,
         .array_layers = image->vk.array_layers,
         .image_extent = {layout->width_px, layout->height_px,
                          image->vk.extent.depth},
         .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
         .mip_level = level,
         .base_array_layer = region->imageSubresource.baseArrayLayer,
         .layer_count = region->imageSubresource.layerCount,
         .image_offset = region->imageOffset,
         .copy_extent = region->imageExtent,
         .buffer_row_length = region->bufferRowLength,
         .buffer_image_height = region->bufferImageHeight,
      };
      struct hk_g17p_uncompressed_copy_plan plan;
      ASSERTED const bool planned =
         hk_g17p_uncompressed_buffer_to_image_copy_plan(
            &copy, region->bufferOffset, buffer->vk.size, &plan);
      assert(planned);

      const struct ail_tile tile = layout->tilesize_el[level];
      struct hk_g17p_tile_address_config tiles;
      const bool level_comp = ail_is_level_logically_compressed(layout, level);
      struct hk_g17p_metadata_grid grid = {0};
      if (!hk_g17p_tile_address_config_init(layout->stride_el[level],
                                            tile.width_el, tile.height_el,
                                            &tiles) ||
          (level_comp &&
           !hk_g17p_metadata_grid_init(
              ail_metadata_width_tl((struct ail_layout *)layout, level),
              ail_metadata_height_tl((struct ail_layout *)layout, level),
              &grid))) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
         return true;
      }

      const struct hk_m5_r11_copy_key key = {
         .key_type = HK_META_OBJECT_KEY_M5_R11_COPY,
         .src_mode = level_comp ? HK_M5_R11_COPY_SRC_HYBRID
                                : HK_M5_R11_COPY_SRC_RAW32,
         .src_is_3d = false,
         .src_tiled = true,
         .dst_tiled = false,
      };
      VkPipelineLayout playout;
      VkPipeline pipeline;
      VkResult result = hk_m5_r11_copy_pipeline(dev, &key, &playout, &pipeline);
      if (unlikely(result != VK_SUCCESS)) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return true;
      }

      disp->CmdBindPipeline(handle, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
      const uint64_t dst_base =
         hk_buffer_address_rw(buffer, region->bufferOffset);
      const bool batch_2d = image->vk.image_type == VK_IMAGE_TYPE_2D;
      const uint32_t max_z =
         dev->vk.physical->properties.maxComputeWorkGroupCount[2]
            ? dev->vk.physical->properties.maxComputeWorkGroupCount[2]
            : 65535u;

      for (uint32_t s = 0; s < plan.slice_count;) {
         const uint32_t chunk =
            batch_2d ? MIN2(plan.slice_count - s, max_z) : 1u;
         const uint32_t slice = plan.first_slice + s;
         if (level_comp) {
            VkImageView src_view;
            const VkImageViewUsageCreateInfo usage = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
               .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
            };
            const VkImageViewCreateInfo view_info = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
               .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
               .pNext = &usage,
               .image = hk_image_to_handle(image),
               .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
               .format = VK_FORMAT_B10G11R11_UFLOAT_PACK32,
               .subresourceRange = {
                  .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                  .baseMipLevel = level,
                  .levelCount = 1,
                  .baseArrayLayer = slice,
                  .layerCount = chunk,
               },
            };
            result = vk_meta_create_image_view(&cmd->vk, &dev->meta, &view_info,
                                               &src_view);
            if (unlikely(result != VK_SUCCESS)) {
               vk_command_buffer_set_error(&cmd->vk, result);
               return true;
            }
            const VkDescriptorImageInfo img_info = {
               .imageLayout = info->srcImageLayout,
               .imageView = src_view,
            };
            const VkWriteDescriptorSet write = {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstBinding = 0,
               .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
               .descriptorCount = 1,
               .pImageInfo = &img_info,
            };
            disp->CmdPushDescriptorSetKHR(handle,
                                          VK_PIPELINE_BIND_POINT_COMPUTE,
                                          playout, 0, 1, &write);
         }

         const struct hk_m5_r11_copy_push push = {
            .dst_addr = dst_base + (uint64_t)s * plan.buffer_slice_stride_B,
            .src_body = img_base + ail_get_layer_level_B(layout, slice, level),
            .src_meta =
               level_comp
                  ? (img_base + layout->metadata_offset_B +
                     (uint64_t)slice * layout->compression_layer_stride_B +
                     layout->level_offsets_compressed_B[level])
                  : 0,
            .dst_layer_stride_B = chunk > 1 ? plan.buffer_slice_stride_B : 0,
            .src_body_layer_stride_B = chunk > 1 ? layout->layer_stride_B : 0,
            .src_meta_layer_stride_B =
               (chunk > 1 && level_comp) ? layout->compression_layer_stride_B
                                         : 0,
            .width = plan.width_el,
            .height = plan.height_el,
            .src_x0 = plan.base_x_el,
            .src_y0 = plan.base_y_el,
            .dst_x0 = 0,
            .dst_y0 = 0,
            .src_pitch_or_tpr = tiles.tiles_per_row,
            .dst_pitch_or_tpr = (uint32_t)plan.buffer_row_stride_B,
            .src_tile_w_log2 = tiles.tile_width_log2,
            .src_tile_h_log2 = tiles.tile_height_log2,
            .meta_intl_bits = grid.interleave_bits,
            .meta_major_x = grid.major_is_x,
         };
         disp->CmdPushConstants(handle, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                sizeof(push), &push);
         hk_meta_reserve_compute_attachment_pair(cmd, img_base, layout->size_B,
                                                 dst_base, plan.buffer_span_B);
         disp->CmdDispatch(handle, DIV_ROUND_UP(plan.width_el, 8),
                           DIV_ROUND_UP(plan.height_el, 8), chunk);
         hk_meta_record_compute_attachment_pair(cmd, img_base, layout->size_B,
                                                dst_base, plan.buffer_span_B);
         s += chunk;
      }
   }

   return true;
}

static bool
hk_m5_r11_compressed_src_mode(VkFormat format, uint8_t *mode_out,
                              VkFormat *view_fmt_out)
{
   if (format == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
      *mode_out = HK_M5_R11_COPY_SRC_HYBRID;
      *view_fmt_out = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
      return true;
   }
   const VkFormat view_fmt = hk_meta_compressed_copy_format(format);
   *view_fmt_out = view_fmt;
   switch (view_fmt) {
   case VK_FORMAT_R8G8B8A8_UINT:
      *mode_out = HK_M5_R11_COPY_SRC_RGBA8_UINT;
      return true;
   case VK_FORMAT_A2B10G10R10_UINT_PACK32:
      *mode_out = HK_M5_R11_COPY_SRC_R10G10B10A2_UINT;
      return true;
   case VK_FORMAT_R16G16_UINT:
      *mode_out = HK_M5_R11_COPY_SRC_R16G16_UINT;
      return true;
   case VK_FORMAT_R32_UINT:
      *mode_out = HK_M5_R11_COPY_SRC_R32_UINT;
      return true;
   default:
      return false;
   }
}

static bool
hk_m5_copy_compressed_r11_image(struct hk_cmd_buffer *cmd, struct hk_image *src,
                                struct hk_image *dst,
                                const VkCopyImageInfo2 *info)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!(hk_m5_is_compressed_r11(src) || hk_m5_is_compressed_r11(dst)) ||
       info->regionCount == 0 || src->plane_count != 1 ||
       dst->plane_count != 1 || src->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       dst->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       !hk_g17p_transfer_src_layout_supported(info->srcImageLayout) ||
       !hk_g17p_transfer_dst_layout_supported(info->dstImageLayout))
      return false;

   const struct ail_layout *src_layout = &src->planes[0].layout;
   const struct ail_layout *dst_layout = &dst->planes[0].layout;
   if ((src_layout->tiling != AIL_TILING_GPU &&
        src_layout->tiling != AIL_TILING_LINEAR) ||
       (dst_layout->tiling != AIL_TILING_GPU &&
        dst_layout->tiling != AIL_TILING_LINEAR) ||
       ail_get_blocksize_B(src_layout) != 4 ||
       ail_get_blocksize_B(dst_layout) != 4 ||
       vk_format_get_blockwidth(src->vk.format) != 1 ||
       vk_format_get_blockheight(src->vk.format) != 1 ||
       vk_format_get_blockwidth(dst->vk.format) != 1 ||
       vk_format_get_blockheight(dst->vk.format) != 1)
      return false;

   /* Compressed destination images must be decompressible in place so we can
    * write raw 32-bit words directly into their GPU-tiled body. */
   if (dst_layout->compressed) {
      uint32_t pack_mode;
      if (!hk_g17p_decompress_image_type_supported(dst->vk.image_type) ||
          !hk_g17p_decompress_pack_mode(
             ail_pixel_format[dst_layout->format].channels, &pack_mode))
         return false;
   }

   /* Validate all regions and src format support before emitting commands. */
   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageCopy2 *region = &info->pRegions[r];
      if (region->srcSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          region->dstSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          region->srcSubresource.mipLevel >= src->vk.mip_levels ||
          region->dstSubresource.mipLevel >= dst->vk.mip_levels ||
          region->extent.width == 0 || region->extent.height == 0)
         return false;
      const uint32_t src_level = region->srcSubresource.mipLevel;
      const uint32_t dst_level = region->dstSubresource.mipLevel;
      if (src_layout->compressed &&
          ail_is_level_logically_compressed(src_layout, src_level)) {
         uint8_t mode;
         VkFormat vf;
         if (!hk_m5_r11_compressed_src_mode(src->vk.format, &mode, &vf))
            return false;
      }
      struct hk_g17p_tile_address_config tc;
      if (src_layout->tiling == AIL_TILING_GPU &&
          !hk_g17p_tile_address_config_init(
             src_layout->stride_el[src_level],
             src_layout->tilesize_el[src_level].width_el,
             src_layout->tilesize_el[src_level].height_el, &tc))
         return false;
      if (dst_layout->tiling == AIL_TILING_GPU &&
          !hk_g17p_tile_address_config_init(
             dst_layout->stride_el[dst_level],
             dst_layout->tilesize_el[dst_level].width_el,
             dst_layout->tilesize_el[dst_level].height_el, &tc))
         return false;
      const uint32_t src_slices =
         src->vk.image_type == VK_IMAGE_TYPE_3D
            ? region->extent.depth
            : vk_image_subresource_layer_count(&src->vk,
                                               &region->srcSubresource);
      const uint32_t dst_slices =
         dst->vk.image_type == VK_IMAGE_TYPE_3D
            ? region->extent.depth
            : vk_image_subresource_layer_count(&dst->vk,
                                               &region->dstSubresource);
      VkImageCopy2 last;
      if (!src_slices ||
          !hk_g17p_image_copy_slice(dev->dev.chip, src->vk.image_type,
                                    dst->vk.image_type, src_slices, dst_slices,
                                    region, src_slices - 1, &last))
         return false;
   }

   const uint64_t src_base = hk_image_base_address(src, 0);
   const uint64_t dst_base = hk_image_base_address(dst, 0);
   if (!src_base || !dst_base)
      return false;

   const bool cross_image_va_overlap =
      src != dst && hk_g17p_va_ranges_overlap(src_base, src_layout->size_B,
                                              dst_base, dst_layout->size_B);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkCommandBuffer handle = vk_command_buffer_to_handle(&cmd->vk);
   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageCopy2 *region = &info->pRegions[r];
      const uint32_t src_level = region->srcSubresource.mipLevel;
      const uint32_t dst_level = region->dstSubresource.mipLevel;
      const uint32_t src_first =
         src->vk.image_type == VK_IMAGE_TYPE_3D
            ? (uint32_t)region->srcOffset.z
            : region->srcSubresource.baseArrayLayer;
      const uint32_t dst_first =
         dst->vk.image_type == VK_IMAGE_TYPE_3D
            ? (uint32_t)region->dstOffset.z
            : region->dstSubresource.baseArrayLayer;
      const uint32_t src_slices =
         src->vk.image_type == VK_IMAGE_TYPE_3D
            ? region->extent.depth
            : vk_image_subresource_layer_count(&src->vk,
                                               &region->srcSubresource);
      const uint32_t dst_slices =
         dst->vk.image_type == VK_IMAGE_TYPE_3D
            ? region->extent.depth
            : vk_image_subresource_layer_count(&dst->vk,
                                               &region->dstSubresource);

      const bool opt_img_sparse_conflict =
         hk_cdm_opt_img_alias_active(dev) &&
         ((src->vk.create_flags | dst->vk.create_flags) &
          VK_IMAGE_CREATE_SPARSE_BINDING_BIT) != 0;
      if (r > 0) {
         bool conflict = hk_cmd_alias_scope(cmd) ||
                         cmd->state.sparse_ro_xfer_write ||
                         opt_img_sparse_conflict ||
                         cross_image_va_overlap;
         for (uint32_t j = 0; j < r && !conflict; ++j) {
            const VkImageCopy2 *prev = &info->pRegions[j];
            const uint32_t prev_src_first =
               src->vk.image_type == VK_IMAGE_TYPE_3D
                  ? (uint32_t)prev->srcOffset.z
                  : prev->srcSubresource.baseArrayLayer;
            const uint32_t prev_dst_first =
               dst->vk.image_type == VK_IMAGE_TYPE_3D
                  ? (uint32_t)prev->dstOffset.z
                  : prev->dstSubresource.baseArrayLayer;
            const uint32_t prev_src_slices =
               src->vk.image_type == VK_IMAGE_TYPE_3D
                  ? prev->extent.depth
                  : vk_image_subresource_layer_count(&src->vk,
                                                     &prev->srcSubresource);
            const uint32_t prev_dst_slices =
               dst->vk.image_type == VK_IMAGE_TYPE_3D
                  ? prev->extent.depth
                  : vk_image_subresource_layer_count(&dst->vk,
                                                     &prev->dstSubresource);
            conflict = hk_m5_r11_slice_ranges_overlap(
               dst_level, dst_first, dst_slices, prev->dstSubresource.mipLevel,
               prev_dst_first, prev_dst_slices);
            if (!conflict && src_base == dst_base) {
               conflict =
                  hk_m5_r11_slice_ranges_overlap(
                     src_level, src_first, src_slices,
                     prev->dstSubresource.mipLevel, prev_dst_first,
                     prev_dst_slices) ||
                  hk_m5_r11_slice_ranges_overlap(
                     dst_level, dst_first, dst_slices,
                     prev->srcSubresource.mipLevel, prev_src_first,
                     prev_src_slices);
            }
         }
         if (conflict)
            hk_m5_r11_compute_barrier(cmd);
      }

      const bool same_mem = src_base == dst_base && src_level == dst_level;
      const bool src_dst_may_overlap =
         same_mem || hk_cmd_alias_scope(cmd) ||
         cmd->state.sparse_ro_xfer_write || opt_img_sparse_conflict ||
         cross_image_va_overlap;

      if (dst_layout->compressed &&
          ail_is_level_logically_compressed(dst_layout, dst_level)) {
         const bool can_discard_covered =
            !same_mem && !cross_image_va_overlap &&
            !(dst->vk.create_flags & VK_IMAGE_CREATE_SPARSE_ALIASED_BIT);
         if (!hk_m5_r11_prepare_compressed_dst_rect(
                cmd, dst, dst_level, dst_first, dst_slices,
                (uint32_t)region->dstOffset.x, (uint32_t)region->dstOffset.y,
                region->extent.width, region->extent.height,
                can_discard_covered, src_dst_may_overlap)) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FEATURE_NOT_PRESENT);
            break;
         }
      }

      const bool src_comp =
         src_layout->compressed &&
         ail_is_level_logically_compressed(src_layout, src_level);
      uint8_t src_mode = HK_M5_R11_COPY_SRC_RAW32;
      VkFormat src_view_fmt = src->vk.format;
      if (src_comp) {
         ASSERTED const bool mode_ok =
            hk_m5_r11_compressed_src_mode(src->vk.format, &src_mode,
                                          &src_view_fmt);
         assert(mode_ok);
      }

      const bool src_tiled = src_layout->tiling == AIL_TILING_GPU;
      const bool dst_tiled = dst_layout->tiling == AIL_TILING_GPU;
      struct hk_g17p_tile_address_config src_tc = {0}, dst_tc = {0};
      if (src_tiled) {
         ASSERTED const bool ok = hk_g17p_tile_address_config_init(
            src_layout->stride_el[src_level],
            src_layout->tilesize_el[src_level].width_el,
            src_layout->tilesize_el[src_level].height_el, &src_tc);
         assert(ok);
      }
      if (dst_tiled) {
         ASSERTED const bool ok = hk_g17p_tile_address_config_init(
            dst_layout->stride_el[dst_level],
            dst_layout->tilesize_el[dst_level].width_el,
            dst_layout->tilesize_el[dst_level].height_el, &dst_tc);
         assert(ok);
      }
      struct hk_g17p_metadata_grid src_grid = {0};
      if (src_mode == HK_M5_R11_COPY_SRC_HYBRID &&
          !hk_g17p_metadata_grid_init(
             ail_metadata_width_tl((struct ail_layout *)src_layout, src_level),
             ail_metadata_height_tl((struct ail_layout *)src_layout, src_level),
             &src_grid)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
         break;
      }

      const bool src_is_3d = src->vk.image_type == VK_IMAGE_TYPE_3D;
      const bool dst_is_3d = dst->vk.image_type == VK_IMAGE_TYPE_3D;
      const bool tile_quad =
         (src_mode == HK_M5_R11_COPY_SRC_HYBRID ||
          src_mode == HK_M5_R11_COPY_SRC_RAW32) &&
         src_tiled && dst_tiled && !src_is_3d && !dst_is_3d &&
         (((uint32_t)region->srcOffset.x | (uint32_t)region->srcOffset.y |
           (uint32_t)region->dstOffset.x | (uint32_t)region->dstOffset.y) &
          15u) == 0 &&
         src_tc.tile_width_log2 >= 4 && src_tc.tile_height_log2 >= 4 &&
         src_tc.tile_width_log2 <= 8 && src_tc.tile_height_log2 <= 8 &&
         dst_tc.tile_width_log2 >= 4 && dst_tc.tile_height_log2 >= 4 &&
         dst_tc.tile_width_log2 <= 8 && dst_tc.tile_height_log2 <= 8;
      const struct hk_m5_r11_copy_key key = {
         .key_type = HK_META_OBJECT_KEY_M5_R11_COPY,
         .src_mode = src_mode,
         .src_is_3d = src_comp && src_is_3d,
         .src_tiled = src_tiled,
         .dst_tiled = dst_tiled,
         .tile_quad = tile_quad,
      };
      VkPipelineLayout playout;
      VkPipeline pipeline;
      VkResult result = hk_m5_r11_copy_pipeline(dev, &key, &playout, &pipeline);
      if (unlikely(result != VK_SUCCESS)) {
         vk_command_buffer_set_error(&cmd->vk, result);
         break;
      }

      disp->CmdBindPipeline(handle, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

      const bool batch_2d =
         src->vk.image_type == VK_IMAGE_TYPE_2D &&
         dst->vk.image_type == VK_IMAGE_TYPE_2D && src_slices == dst_slices;
      const uint32_t max_z =
         dev->vk.physical->properties.maxComputeWorkGroupCount[2]
            ? dev->vk.physical->properties.maxComputeWorkGroupCount[2]
            : 65535u;
      const uint32_t gx = tile_quad ? DIV_ROUND_UP(region->extent.width, 16)
                                    : DIV_ROUND_UP(region->extent.width, 8);
      const uint32_t gy = tile_quad ? DIV_ROUND_UP(region->extent.height, 16)
                                    : DIV_ROUND_UP(region->extent.height, 8);

      for (uint32_t s = 0; s < src_slices;) {
         const uint32_t chunk = batch_2d ? MIN2(src_slices - s, max_z) : 1u;
         VkImageCopy2 one;
         ASSERTED const bool sliced = hk_g17p_image_copy_slice(
            dev->dev.chip, src->vk.image_type, dst->vk.image_type, src_slices,
            dst_slices, region, s, &one);
         assert(sliced);
         const uint32_t src_slice =
            src_is_3d ? one.srcOffset.z : one.srcSubresource.baseArrayLayer;
         const uint32_t dst_slice =
            dst_is_3d ? one.dstOffset.z : one.dstSubresource.baseArrayLayer;

         if (src_comp && (!src_is_3d || s == 0)) {
            VkImageView src_view;
            const VkImageViewUsageCreateInfo usage = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
               .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
            };
            const VkImageViewCreateInfo view_info = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
               .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
               .pNext = &usage,
               .image = hk_image_to_handle(src),
               .viewType =
                  src_is_3d ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D_ARRAY,
               .format = src_view_fmt,
               .subresourceRange = {
                  .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                  .baseMipLevel = src_level,
                  .levelCount = 1,
                  .baseArrayLayer = src_is_3d ? 0 : src_slice,
                  .layerCount = src_is_3d ? 1 : chunk,
               },
            };
            result = vk_meta_create_image_view(&cmd->vk, &dev->meta, &view_info,
                                               &src_view);
            if (unlikely(result != VK_SUCCESS)) {
               vk_command_buffer_set_error(&cmd->vk, result);
               break;
            }
            const VkDescriptorImageInfo img_info = {
               .imageLayout = info->srcImageLayout,
               .imageView = src_view,
            };
            const VkWriteDescriptorSet write = {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstBinding = 0,
               .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
               .descriptorCount = 1,
               .pImageInfo = &img_info,
            };
            disp->CmdPushDescriptorSetKHR(handle,
                                          VK_PIPELINE_BIND_POINT_COMPUTE,
                                          playout, 0, 1, &write);
         }

         const struct hk_m5_r11_copy_push push = {
            .dst_addr =
               dst_base + ail_get_layer_level_B(dst_layout, dst_slice, dst_level),
            .src_body =
               src_base + ail_get_layer_level_B(src_layout, src_slice, src_level),
            .src_meta =
               src_mode == HK_M5_R11_COPY_SRC_HYBRID
                  ? (src_base + src_layout->metadata_offset_B +
                     (uint64_t)src_slice *
                        src_layout->compression_layer_stride_B +
                     src_layout->level_offsets_compressed_B[src_level])
                  : 0,
            .dst_layer_stride_B = chunk > 1 ? dst_layout->layer_stride_B : 0,
            .src_body_layer_stride_B =
               chunk > 1 ? src_layout->layer_stride_B : 0,
            .src_meta_layer_stride_B =
               (chunk > 1 && src_mode == HK_M5_R11_COPY_SRC_HYBRID)
                  ? src_layout->compression_layer_stride_B
                  : 0,
            .width = region->extent.width,
            .height = region->extent.height,
            .src_x0 = (uint32_t)region->srcOffset.x,
            .src_y0 = (uint32_t)region->srcOffset.y,
            .dst_x0 = (uint32_t)region->dstOffset.x,
            .dst_y0 = (uint32_t)region->dstOffset.y,
            .src_pitch_or_tpr =
               src_tiled ? src_tc.tiles_per_row
                         : ail_get_linear_stride_B(src_layout, src_level),
            .dst_pitch_or_tpr =
               dst_tiled ? dst_tc.tiles_per_row
                         : ail_get_linear_stride_B(dst_layout, dst_level),
            .src_tile_w_log2 = src_tc.tile_width_log2,
            .src_tile_h_log2 = src_tc.tile_height_log2,
            .dst_tile_w_log2 = dst_tc.tile_width_log2,
            .dst_tile_h_log2 = dst_tc.tile_height_log2,
            .meta_intl_bits = src_grid.interleave_bits,
            .meta_major_x = src_grid.major_is_x,
            .src_layer = src_is_3d ? src_slice : 0,
         };
         disp->CmdPushConstants(handle, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                sizeof(push), &push);
         hk_meta_reserve_compute_attachment_pair(cmd, src_base,
                                                 src_layout->size_B, dst_base,
                                                 dst_layout->size_B);
         const bool was_meta_overlap = cmd->state.meta_overlap;
         if (!src_dst_may_overlap)
            cmd->state.meta_overlap = true;
         disp->CmdDispatch(handle, gx, gy, chunk);
         cmd->state.meta_overlap = was_meta_overlap;
         hk_meta_record_compute_attachment_pair(cmd, src_base,
                                                src_layout->size_B, dst_base,
                                                dst_layout->size_B);
         s += chunk;
      }

      if (vk_command_buffer_has_error(&cmd->vk))
         break;
   }

   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
   return true;
}

static bool
hk_bind_point(bool gfx)
{
   return gfx ? VK_PIPELINE_BIND_POINT_GRAPHICS
              : VK_PIPELINE_BIND_POINT_COMPUTE;
}

static void
hk_xfer_copybuffertoimage2(VkCommandBuffer commandBuffer,
                         const VkCopyBufferToImageInfo2 *pCopyBufferToImageInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_buffer, src_buffer, pCopyBufferToImageInfo->srcBuffer);
   VK_FROM_HANDLE(hk_image, dst_image, pCopyBufferToImageInfo->dstImage);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   /* Keep compressed B10G11R11 uploads bit-exact (including non-canonical
    * NaN payloads) by resetting/decompressing touched metadata tiles and
    * writing raw 32-bit words directly into the GPU-tiled body. */
   if (agx_chip_agx3_path(dev->dev.chip) || agx_chip_is_agx2(dev->dev.chip)) {
      /* The bit-exact B10G11R11 path below records its own dispatches:
       * queued tiled uploads go first. */
      if (hk_m5_is_compressed_r11(dst_image))
         hk_tiled_upload_pending_drain(cmd);
      if (hk_m5_copy_compressed_r11_buffer_to_image(
             cmd, src_buffer, dst_image, pCopyBufferToImageInfo))
         return;
   }

   /* Share the native raw tiled upload across HAL300 chips. It preserves
    * partial rectangles without an imageblock round trip or extra firmware job. */
   if (agx_chip_hal300_path(dev->dev.chip) &&
       hk_g17p_copy_uncompressed_buffer_to_image_supported(
          dev, src_buffer, dst_image, pCopyBufferToImageInfo)) {
      struct hk_meta_save save;
      const bool was_xfer_upload = cmd->state.xfer_upload_recording;
      cmd->state.xfer_upload_recording = true;
      hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      hk_g17p_copy_uncompressed_buffer_to_image(
         cmd, src_buffer, dst_image, pCopyBufferToImageInfo);
      hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      cmd->state.xfer_upload_recording = was_xfer_upload;
      return;
   }

   /* On Gen10 storage PBE hardware, upload into losslessly compressed 2D
    * colour images directly from compute instead of a graphics render pass. */
   if (hk_agx3_compressed_buffer_to_image_supported(
          dev, src_buffer, dst_image, pCopyBufferToImageInfo)) {
      hk_tiled_upload_pending_drain(cmd);
      struct hk_meta_save save;
      const bool was_xfer_upload = cmd->state.xfer_upload_recording;
      cmd->state.xfer_upload_recording = true;
      hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      hk_agx3_compressed_buffer_to_image(
         cmd, src_buffer, dst_image, pCopyBufferToImageInfo);
      hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      cmd->state.xfer_upload_recording = was_xfer_upload;
      return;
   }

   /* Upload compressed 2D colour levels through the compute imageblock and
    * compressed PBE on AGX2 and native AGX3B (4-texel/thread 128-bit coalesced
    * loads into a 32x32 tile instead of 1024-thread scalar meta copy or a
    * graphics render pass). */
   if (hk_g17p_block_upload_supported(dev, src_buffer, dst_image,
                                      pCopyBufferToImageInfo)) {
      hk_tiled_upload_pending_drain(cmd);
      struct hk_meta_save save;
      const bool was_xfer_upload = cmd->state.xfer_upload_recording;
      cmd->state.xfer_upload_recording = true;
      hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      hk_g17p_block_upload(cmd, src_buffer, dst_image, pCopyBufferToImageInfo);
      hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      cmd->state.xfer_upload_recording = was_xfer_upload;
      return;
   }

   bool gfx = hk_copy_requires_gfx(dst_image);
   if (agx_chip_agx3_path(dev->dev.chip)) {
      uint8_t plane;
      VkFormat format;
      uint32_t api_block_B, physical_block_B;
      const bool padded_rgb =
         pCopyBufferToImageInfo->regionCount > 0 &&
         hk_g17p_buffer_upload_plane(
            dst_image,
            pCopyBufferToImageInfo->pRegions[0].imageSubresource.aspectMask,
            &plane, &format) &&
         hk_g17p_padded_rgb_layout(dst_image, plane, format, &api_block_B,
                                   &physical_block_B);
      if (padded_rgb) {
         hk_tiled_upload_pending_drain(cmd);
         struct hk_meta_save save;
         hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
         if (!hk_g17p_copy_padded_rgb_buffer_image(
                cmd, dst_image, pCopyBufferToImageInfo->srcBuffer,
                pCopyBufferToImageInfo->regionCount,
                pCopyBufferToImageInfo->pRegions,
                pCopyBufferToImageInfo->dstImageLayout, true))
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FEATURE_NOT_PRESENT);
         hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
         return;
      }
      if (hk_g17p_block_copy_format(dev, dst_image->vk.format)) {
         struct hk_meta_save save;
         const bool was_xfer_upload = cmd->state.xfer_upload_recording;
         cmd->state.xfer_upload_recording = true;
         hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
         if (!hk_g17p_copy_compressed_buffer_to_image(
                cmd, dst_image, pCopyBufferToImageInfo))
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FEATURE_NOT_PRESENT);
         hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
         cmd->state.xfer_upload_recording = was_xfer_upload;
         return;
      }
      if (hk_g17p_copy_uncompressed_buffer_to_image_supported(
             dev, src_buffer, dst_image, pCopyBufferToImageInfo)) {
         struct hk_meta_save save;
         const bool was_xfer_upload = cmd->state.xfer_upload_recording;
         cmd->state.xfer_upload_recording = true;
         hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
         hk_g17p_copy_uncompressed_buffer_to_image(
            cmd, src_buffer, dst_image, pCopyBufferToImageInfo);
         hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
         cmd->state.xfer_upload_recording = was_xfer_upload;
         return;
      }
      /* No downstream path (compressed upload or generic vk_meta) can safely
       * execute an unaligned bufferOffset; fail closed before splitting so
       * multi-region OOB or unsupported unaligned uploads emit zero commands. */
      if (hk_g17p_copy_buffer_to_image_has_unaligned_region(
             dst_image, pCopyBufferToImageInfo)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      /* The raw path takes all regions or none. A depth/stencil upload
       * whose depth plane is compressed mixes a graphics-only region with a
       * raw stencil region, so route each region on its own. */
      if (pCopyBufferToImageInfo->regionCount > 1) {
         for (uint32_t r = 0; r < pCopyBufferToImageInfo->regionCount; ++r) {
            VkCopyBufferToImageInfo2 one = *pCopyBufferToImageInfo;
            one.regionCount = 1;
            one.pRegions = &pCopyBufferToImageInfo->pRegions[r];
            hk_xfer_copybuffertoimage2(commandBuffer, &one);
            if (vk_command_buffer_has_error(&cmd->vk))
               return;
         }
         return;
      }
      if (agx_compute_only(&dev->dev) ||
          !hk_g17p_copy_buffer_to_image_supported(
             dev, dst_image, pCopyBufferToImageInfo)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      gfx = true;
   }
   if (gfx && agx_compute_only(&dev->dev)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   hk_tiled_upload_pending_drain(cmd);
   VkPipelineBindPoint bind_point = hk_bind_point(gfx);

   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, bind_point);

   if (gfx) {
      /* M5 reaches this graphics upload only for a destination the raw
       * upload above refuses, such as a compressed depth plane or colour
       * image. A split depth/stencil destination needs the per-plane aspect
       * views here as well: the interleaved R32G32_UINT alias is a view of
       * plane 0 alone. A colour destination is written through the same
       * integer alias image copies and readbacks use: through its own
       * format, a normalized view would canonicalize the bits it copies
       * (SNORM -1.0 has two encodings). */
      const bool m5 = agx_chip_hal300_path(dev->dev.chip);
      const bool m5_split_zs =
         m5 && hk_split_depth_stencil(dst_image->vk.format);
      const bool m5_color =
         m5 && !vk_format_is_depth_or_stencil(dst_image->vk.format);
      /* M5 compresses layered depth; copy into it a layer at a time through
       * 2D views, as native AGX3 does. */
      const bool layered_depth =
         m5 && dst_image->vk.array_layers > 1 &&
         vk_format_is_depth_or_stencil(dst_image->vk.format) &&
         dst_image->planes[0].layout.compressed;
      struct vk_meta_copy_image_properties dst_props =
         hk_meta_copy_get_image_properties(
            dst_image, dev,
            agx_chip_native_agx3(dev->dev.chip) || m5_split_zs || m5_color ||
               layered_depth,
            m5_split_zs);

      if (agx_chip_native_agx3(dev->dev.chip) || layered_depth) {
         /* Native single-slice EOT views already select the mip and array
          * layer or 3D Z slice. Keep source row/image strides intact while
          * splitting multi-layer and volume regions; no staging copy. */
         for (unsigned r = 0; r < pCopyBufferToImageInfo->regionCount; ++r) {
            VkBufferImageCopy2 region = pCopyBufferToImageInfo->pRegions[r];
            const bool volume =
               dst_image->vk.image_type == VK_IMAGE_TYPE_3D;
            const uint32_t slices = volume
               ? region.imageExtent.depth
               : vk_image_subresource_layer_count(
                    &dst_image->vk, &region.imageSubresource);
            const uint64_t rows = region.bufferImageHeight ?
                                     region.bufferImageHeight : region.imageExtent.height;
            const uint64_t columns = region.bufferRowLength ?
                                        region.bufferRowLength : region.imageExtent.width;
            const VkFormat copy_format = aspect_format(
               dst_image->vk.format, region.imageSubresource.aspectMask);
            const uint64_t pixel_size = vk_format_get_blocksize(copy_format);
            if (columns > UINT64_MAX / rows ||
                columns * rows > UINT64_MAX / pixel_size) {
               vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
               break;
            }
            const uint64_t stride = columns * rows * pixel_size;
            const uint64_t offset = region.bufferOffset;
            if (slices > 1 &&
                stride > (UINT64_MAX - offset) / (slices - 1)) {
               vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
               break;
            }
            const uint32_t base_layer = region.imageSubresource.baseArrayLayer;
            const int32_t base_z = region.imageOffset.z;
            region.imageSubresource.layerCount = 1;
            region.imageExtent.depth = 1;
            VkCopyBufferToImageInfo2 info = *pCopyBufferToImageInfo;
            info.regionCount = 1;
            info.pRegions = &region;
            for (uint32_t slice = 0; slice < slices; ++slice) {
               if (volume)
                  region.imageOffset.z = base_z + (int32_t)slice;
               else
                  region.imageSubresource.baseArrayLayer = base_layer + slice;
               region.bufferOffset = offset + slice * stride;
               vk_meta_copy_buffer_to_image(&cmd->vk, &dev->meta, &info,
                                            &dst_props, bind_point);
               if (vk_command_buffer_has_error(&cmd->vk))
                  break;
            }
            if (vk_command_buffer_has_error(&cmd->vk))
               break;
         }
      } else {
         vk_meta_copy_buffer_to_image(&cmd->vk, &dev->meta, pCopyBufferToImageInfo,
                                      &dst_props, bind_point);
      }
   } else {
      hk_meta_copy_buffer_to_image2(&cmd->vk, &dev->meta,
                                    pCopyBufferToImageInfo);
   }

   hk_meta_end(cmd, &save, bind_point);
}

static void
hk_xfer_copyimagetobuffer2(VkCommandBuffer commandBuffer,
                         const VkCopyImageToBufferInfo2 *pCopyImageToBufferInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_image, src_image, pCopyImageToBufferInfo->srcImage);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
   uint8_t plane;
   VkFormat format;
   uint32_t api_block_B, physical_block_B;
   const bool padded_rgb =
      agx_chip_agx3_path(dev->dev.chip) &&
      pCopyImageToBufferInfo->regionCount > 0 &&
      hk_g17p_buffer_upload_plane(
         src_image,
         pCopyImageToBufferInfo->pRegions[0].imageSubresource.aspectMask,
         &plane, &format) &&
      hk_g17p_padded_rgb_layout(src_image, plane, format, &api_block_B,
                                &physical_block_B);
   if (padded_rgb) {
      if (!hk_g17p_copy_padded_rgb_buffer_image(
             cmd, src_image, pCopyImageToBufferInfo->dstBuffer,
             pCopyImageToBufferInfo->regionCount,
             pCopyImageToBufferInfo->pRegions,
             pCopyImageToBufferInfo->srcImageLayout, false))
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
   } else if (hk_g17p_block_copy_format(dev, src_image->vk.format)) {
      /* A compressed Vulkan copy preserves the encoded block bytes.  The
       * common meta path samples and decodes the source, so use the symmetric
       * raw AIL-addressed path on G17P instead. */
      if (!hk_g17p_copy_compressed_image_to_buffer(
             cmd, src_image, pCopyImageToBufferInfo))
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
   } else if ((agx_chip_agx3_path(dev->dev.chip) ||
               agx_chip_is_agx2(dev->dev.chip)) &&
              hk_m5_copy_compressed_r11_image_to_buffer(
                 cmd, src_image, pCopyImageToBufferInfo)) {
      /* Handled read-only and bit-exact via hybrid metadata/raw-body copy. */
   } else {
      bool unaligned_rejected = false;
      if (hk_g17p_copy_uncompressed_image_to_buffer_unaligned_compat(
             cmd, src_image, pCopyImageToBufferInfo, &unaligned_rejected)) {
         /* Bounded app-compatibility fallback for spec-invalid unaligned
          * bufferOffset readbacks via byte-safe libagx_copy_image. */
      } else if (unaligned_rejected) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      } else {
         hk_meta_copy_image_to_buffer2(&cmd->vk, &dev->meta,
                                       pCopyImageToBufferInfo);
      }
   }
   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
}

static bool
hk_ail_layouts_identical_gpu(const struct ail_layout *a,
                             const struct ail_layout *b)
{
   if (a->tiling != AIL_TILING_GPU || b->tiling != AIL_TILING_GPU ||
       a->compressed != b->compressed ||
       util_format_linear(a->format) != util_format_linear(b->format) ||
       a->width_px != b->width_px || a->height_px != b->height_px ||
       a->depth_px != b->depth_px || a->sample_count_sa != b->sample_count_sa ||
       a->levels != b->levels || a->size_B == 0 || a->size_B != b->size_B ||
       a->layer_stride_B != b->layer_stride_B ||
       a->metadata_offset_B != b->metadata_offset_B ||
       a->compression_layer_stride_B != b->compression_layer_stride_B ||
       a->page_aligned_layers != b->page_aligned_layers ||
       a->level_offsets_B[a->levels] != b->level_offsets_B[b->levels])
      return false;

   for (unsigned l = 0; l < a->levels; ++l) {
      if (a->level_offsets_B[l] != b->level_offsets_B[l] ||
          a->stride_el[l] != b->stride_el[l] ||
          a->tilesize_el[l].width_el != b->tilesize_el[l].width_el ||
          a->tilesize_el[l].height_el != b->tilesize_el[l].height_el)
         return false;
      if (a->compressed && ail_is_level_allocated_compressed(a, l) &&
          a->level_offsets_compressed_B[l] != b->level_offsets_compressed_B[l])
         return false;
   }
   return true;
}

static uint64_t
hk_ail_level_metadata_size_B(const struct ail_layout *layout, unsigned level)
{
   assert(ail_is_level_allocated_compressed(layout, level));
   const uint64_t start = layout->level_offsets_compressed_B[level];
   const uint64_t end =
      (level + 1 < layout->levels &&
       ail_is_level_allocated_compressed(layout, level + 1))
         ? layout->level_offsets_compressed_B[level + 1]
         : layout->compression_layer_stride_B;
   return end > start ? end - start : 0;
}

/*
 * Whether a whole-image copy between two compressed colour images should go
 * through the tile renderer instead of the raw copy below.
 *
 * Lossless compression keeps the full-size backing store, and the raw copy
 * loads and stores all of it, however little of it the compressed data uses.
 * The tile pass samples the source and stores the destination compressed, so
 * it moves only the compressed bytes. It does not load the destination: the
 * region covers it.
 *
 * Only take it when it is exact and a render is allowed:
 *  - both images are copied through the same integer view, so no channel is
 *    converted (B10G11R11 and the packed UNORM formats have no such view);
 *  - one single-sample 2D layer and level, which is one render;
 *  - the queue family has graphics. The others are there to run beside the
 *    renders, not to add one.
 */
static bool
hk_compressed_copy_use_tile_pass(const struct hk_cmd_buffer *cmd,
                                 const struct hk_image *src,
                                 const struct hk_image *dst,
                                 const VkCopyImageInfo2 *info)
{
   const struct hk_physical_device *pdev =
      hk_device_physical(hk_cmd_buffer_device(cmd));
   const uint32_t family = cmd->vk.pool->queue_family_index;

   if (info->regionCount != 1 || src->plane_count != 1 ||
       dst->plane_count != 1 || src->vk.image_type != VK_IMAGE_TYPE_2D ||
       src->vk.samples != VK_SAMPLE_COUNT_1_BIT || src->vk.mip_levels != 1 ||
       src->vk.array_layers != 1 ||
       info->pRegions[0].srcSubresource.aspectMask !=
          VK_IMAGE_ASPECT_COLOR_BIT ||
       !src->planes[0].layout.compressed || !dst->planes[0].layout.compressed ||
       !hk_tile_copy_worth_pass(src->planes[0].layout.size_B) ||
       family >= pdev->queue_family_count ||
       !(pdev->queue_families[family].queue_flags & VK_QUEUE_GRAPHICS_BIT))
      return false;

   const VkFormat view = hk_meta_compressed_copy_format(src->vk.format);
   return vk_format_is_int(view) &&
          view == hk_meta_compressed_copy_format(dst->vk.format);
}

/* Whole planes with identical layouts can skip unused solid tile bytes. */
static bool
hk_copy_solid_tiles(struct hk_cmd_buffer *cmd, struct hk_image *src,
                    struct hk_image *dst, unsigned p)
{
   struct ail_layout *layout = &src->planes[p].layout;
   const struct ail_tile meta_tile = ail_metadata_tile(layout);
   const unsigned blocksize_B = util_format_get_blocksize(layout->format);

   if (src->vk.image_type != VK_IMAGE_TYPE_2D || src->vk.array_layers != 1 ||
       layout->levels != 1 || layout->depth_px != 1 ||
       layout->sample_count_sa != 1 || layout->mipmapped_z ||
       !layout->compressed || !ail_is_level_logically_compressed(layout, 0) ||
       meta_tile.width_el != 16 || meta_tile.height_el != 16 ||
       layout->tilesize_el[0].width_el < 16 ||
       layout->tilesize_el[0].height_el < 16 ||
       (blocksize_B != 2 && blocksize_B != 4 && blocksize_B != 8 &&
        blocksize_B != 16))
      return false;

   const uint32_t width_tl = ail_metadata_width_tl(layout, 0);
   const uint32_t height_tl = ail_metadata_height_tl(layout, 0);
   const uint64_t meta_offs =
      layout->metadata_offset_B + layout->level_offsets_compressed_B[0];
   const uint64_t body_offs = ail_get_layer_level_B(layout, 0, 0);
   const uint64_t src_base = hk_image_base_address(src, p);
   const uint64_t dst_base = hk_image_base_address(dst, p);
   const bool was_overlap = hk_xfer_overlap_begin(
      cmd, &(struct hk_xfer_range){src_base, src_base + layout->size_B,
                                   dst_base, dst_base + layout->size_B});
   const enum agx_barrier barrier =
      hk_meta_overlap_barrier(hk_cmd_buffer_device(cmd));

   const bool was_global_store = cmd->state.xfer_global_store_recording;
   if (cmd->state.xfer_upload_recording)
      cmd->state.xfer_global_store_recording = true;
   libagx_copy_solid_tiles(cmd, agx_2d(width_tl * 32, height_tl), barrier,
                           dst_base + meta_offs, dst_base + body_offs,
                           src_base + meta_offs, src_base + body_offs, width_tl,
                           height_tl, layout->tilesize_el[0].width_el,
                           layout->tilesize_el[0].height_el, blocksize_B / 2,
                           (uint32_t)ail_tile_mode_solid(layout->format));
   cmd->state.xfer_global_store_recording = was_global_store;
   hk_note_tiled_xfer_write(cmd);
   hk_xfer_overlap_end(cmd, was_overlap);
   return true;
}

/*
 * Fast 128-bit raw compute copy for identical GPU-tiled images (AGX3 / M5).
 *
 * When source and destination have byte-identical AIL layouts (including
 * compressed color targets, compressed/uncompressed D32S8 depth+stencil, and
 * uncompressed MSAA images) and the copy covers whole planes or whole
 * single-mip layers, copy the tiled body (and compression metadata) directly
 * with 128-bit uvec4 compute loads/stores via hk_copy_batch — avoiding
 * decompress+recompress or multi-pass graphics render passes. Large compressed
 * colour images are left to the tile renderer, which moves fewer bytes
 * (hk_compressed_copy_use_tile_pass()).
 */
static bool
hk_agx3_copy_identical_image(struct hk_cmd_buffer *cmd, struct hk_image *src,
                             struct hk_image *dst,
                             const VkCopyImageInfo2 *info)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!agx_chip_agx3_path(dev->dev.chip) || info->regionCount == 0 ||
       src->vk.image_type != dst->vk.image_type ||
       src->vk.samples != dst->vk.samples ||
       src->vk.mip_levels != dst->vk.mip_levels ||
       src->vk.array_layers != dst->vk.array_layers ||
       src->plane_count != dst->plane_count ||
       src->vk.extent.width != dst->vk.extent.width ||
       src->vk.extent.height != dst->vk.extent.height ||
       src->vk.extent.depth != dst->vk.extent.depth ||
       (src->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) ||
       (dst->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) ||
       (dst->g17p_storage_decomp &&
        p_atomic_read(&dst->g17p_storage_demoted)) ||
       !hk_g17p_transfer_src_layout_supported(info->srcImageLayout) ||
       !hk_g17p_transfer_dst_layout_supported(info->dstImageLayout))
      return false;

   /* Allow exact format matches as well as sRGB <-> linear pairs (e.g.
    * RGBA8_UNORM <-> RGBA8_SRGB, BGRA8_UNORM <-> BGRA8_SRGB), which share
    * byte-identical GPU-tiled payloads and compression metadata. */
   if (src->vk.format != dst->vk.format) {
      if (src->plane_count != 1 ||
          vk_format_is_depth_or_stencil(src->vk.format) ||
          vk_format_is_depth_or_stencil(dst->vk.format))
         return false;
      const enum pipe_format sp = hk_format_to_pipe_format(src->vk.format);
      const enum pipe_format dp = hk_format_to_pipe_format(dst->vk.format);
      if (sp == PIPE_FORMAT_NONE ||
          util_format_linear(sp) != util_format_linear(dp))
         return false;
   }

   /* Graphics-stage PBE imageStore writes to compressed storage images stay in
    * the PBE/compression coherency domain and race with out-of-band raw device
    * loads. Raw writes to a compressed destination can also leave texture reads
    * with stale metadata (0xffffffff / -NaN), see
    * agx_chip_raw_metadata_writes_stale().
    * Compressed MSAA images also achieve high hardware compression ratios
    * where copying the full uncompressed backing store transfers far more DRAM
    * traffic than the compressed meta path. */
   const VkImageUsageFlags all_usage =
      src->vk.usage | dst->vk.usage |
      src->vk.stencil_usage | dst->vk.stencil_usage;
   const bool disallow_compressed =
      agx_chip_raw_metadata_writes_stale(dev->dev.chip) ||
      (all_usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0 ||
      src->vk.samples > VK_SAMPLE_COUNT_1_BIT;

   /* Single-mip whole-plane or whole-layer copies, or full multi-mip all-layer
    * copies. Keep the staging span array small and stack-allocated. */
   struct raw_span {
      uint64_t src_addr;
      uint64_t dst_addr;
      uint64_t size;
      uint8_t plane;
   };
   struct raw_span spans[64];
   unsigned span_count = 0;

   if (src->vk.mip_levels == 1) {
      for (uint32_t r = 0; r < info->regionCount; ++r) {
         const VkImageCopy2 *region = &info->pRegions[r];
         if (region->srcSubresource.aspectMask !=
                region->dstSubresource.aspectMask ||
             region->srcSubresource.mipLevel != 0 ||
             region->dstSubresource.mipLevel != 0 ||
             region->srcOffset.x != 0 || region->srcOffset.y != 0 ||
             region->srcOffset.z != 0 || region->dstOffset.x != 0 ||
             region->dstOffset.y != 0 || region->dstOffset.z != 0 ||
             region->extent.width != src->vk.extent.width ||
             region->extent.height != src->vk.extent.height ||
             region->extent.depth != src->vk.extent.depth)
            return false;

         const uint32_t src_layers = vk_image_subresource_layer_count(
            &src->vk, &region->srcSubresource);
         const uint32_t dst_layers = vk_image_subresource_layer_count(
            &dst->vk, &region->dstSubresource);
         if (src_layers == 0 || src_layers != dst_layers ||
             region->srcSubresource.baseArrayLayer + src_layers >
                src->vk.array_layers ||
             region->dstSubresource.baseArrayLayer + dst_layers >
                dst->vk.array_layers)
            return false;

         struct hk_g17p_copy_aspect_plan aspects;
         if (!hk_g17p_copy_aspect_plan(region->srcSubresource.aspectMask,
                                       region->dstSubresource.aspectMask,
                                       &aspects))
            return false;

         const bool whole_plane =
            region->srcSubresource.baseArrayLayer == 0 &&
            region->dstSubresource.baseArrayLayer == 0 &&
            src_layers == src->vk.array_layers;

         for (unsigned a = 0; a < aspects.count; ++a) {
            const uint8_t p = hk_image_aspects_to_plane(src, aspects.src[a]);
            if (p >= src->plane_count ||
                p != hk_image_aspects_to_plane(dst, aspects.dst[a]))
               return false;

            const struct ail_layout *sl = &src->planes[p].layout;
            const struct ail_layout *dl = &dst->planes[p].layout;
            if (!hk_ail_layouts_identical_gpu(sl, dl))
               return false;
            if (sl->compressed && disallow_compressed)
               return false;

            const uint64_t src_base = hk_image_base_address(src, p);
            const uint64_t dst_base = hk_image_base_address(dst, p);
            if (!src_base || !dst_base)
               return false;

            if (whole_plane) {
               if (src_base != dst_base &&
                   hk_compressed_copy_use_tile_pass(cmd, src, dst, info))
                  return false;
               if (span_count >= ARRAY_SIZE(spans))
                  return false;
               spans[span_count++] = (struct raw_span){
                  .src_addr = src_base,
                  .dst_addr = dst_base,
                  .size = sl->size_B,
                  .plane = p,
               };
            } else {
               if (src->vk.image_type != VK_IMAGE_TYPE_2D ||
                   !sl->layer_stride_B)
                  return false;
               const uint64_t body_size =
                  (uint64_t)src_layers * sl->layer_stride_B;
               const uint64_t src_body =
                  src_base + (uint64_t)region->srcSubresource.baseArrayLayer *
                                sl->layer_stride_B;
               const uint64_t dst_body =
                  dst_base + (uint64_t)region->dstSubresource.baseArrayLayer *
                                sl->layer_stride_B;
               if (span_count + (sl->compressed ? 2u : 1u) > ARRAY_SIZE(spans))
                  return false;
               spans[span_count++] = (struct raw_span){
                  .src_addr = src_body,
                  .dst_addr = dst_body,
                  .size = body_size,
                  .plane = p,
               };
               if (sl->compressed) {
                  if (!sl->compression_layer_stride_B)
                     return false;
                  const uint64_t meta_size =
                     (uint64_t)src_layers * sl->compression_layer_stride_B;
                  const uint64_t src_meta =
                     src_base + sl->metadata_offset_B +
                     (uint64_t)region->srcSubresource.baseArrayLayer *
                        sl->compression_layer_stride_B;
                  const uint64_t dst_meta =
                     dst_base + sl->metadata_offset_B +
                     (uint64_t)region->dstSubresource.baseArrayLayer *
                        sl->compression_layer_stride_B;
                  spans[span_count++] = (struct raw_span){
                     .src_addr = src_meta,
                     .dst_addr = dst_meta,
                     .size = meta_size,
                     .plane = p,
                  };
               }
            }
         }
      }
   } else {
      if (src->vk.mip_levels > 31)
         return false;
      uint32_t mip_mask[3] = {0};
      bool all_full_layers = true;
      for (uint32_t r = 0; r < info->regionCount; ++r) {
         const VkImageCopy2 *region = &info->pRegions[r];
         const uint32_t level = region->srcSubresource.mipLevel;
         if (region->srcSubresource.aspectMask !=
                region->dstSubresource.aspectMask ||
             level != region->dstSubresource.mipLevel ||
             level >= src->vk.mip_levels ||
             region->srcOffset.x != 0 || region->srcOffset.y != 0 ||
             region->srcOffset.z != 0 || region->dstOffset.x != 0 ||
             region->dstOffset.y != 0 || region->dstOffset.z != 0)
            return false;

         const VkExtent3D mip_ext = vk_image_mip_level_extent(&src->vk, level);
         if (region->extent.width != mip_ext.width ||
             region->extent.height != mip_ext.height ||
             region->extent.depth != mip_ext.depth)
            return false;

         const uint32_t src_layers = vk_image_subresource_layer_count(
            &src->vk, &region->srcSubresource);
         const uint32_t dst_layers = vk_image_subresource_layer_count(
            &dst->vk, &region->dstSubresource);
         if (src_layers == 0 || src_layers != dst_layers ||
             region->srcSubresource.baseArrayLayer + src_layers >
                src->vk.array_layers ||
             region->dstSubresource.baseArrayLayer + dst_layers >
                dst->vk.array_layers)
            return false;

         if (region->srcSubresource.baseArrayLayer != 0 ||
             region->dstSubresource.baseArrayLayer != 0 ||
             src_layers != src->vk.array_layers)
            all_full_layers = false;

         struct hk_g17p_copy_aspect_plan aspects;
         if (!hk_g17p_copy_aspect_plan(region->srcSubresource.aspectMask,
                                       region->dstSubresource.aspectMask,
                                       &aspects))
            return false;

         for (unsigned a = 0; a < aspects.count; ++a) {
            const uint8_t p = hk_image_aspects_to_plane(src, aspects.src[a]);
            if (p >= src->plane_count || p >= ARRAY_SIZE(mip_mask) ||
                p != hk_image_aspects_to_plane(dst, aspects.dst[a]))
               return false;
            mip_mask[p] |= BITFIELD_BIT(level);
         }
      }

      const uint32_t full_mask = BITFIELD_MASK(src->vk.mip_levels);
      bool all_full_mips = all_full_layers;
      for (unsigned p = 0; p < src->plane_count && all_full_mips; ++p) {
         if (mip_mask[p] && mip_mask[p] != full_mask)
            all_full_mips = false;
      }

      if (all_full_mips) {
         for (unsigned p = 0; p < src->plane_count; ++p) {
            if (!mip_mask[p])
               continue;
            const struct ail_layout *sl = &src->planes[p].layout;
            const struct ail_layout *dl = &dst->planes[p].layout;
            if (!hk_ail_layouts_identical_gpu(sl, dl))
               return false;
            if (sl->compressed && disallow_compressed)
               return false;
            const uint64_t src_base = hk_image_base_address(src, p);
            const uint64_t dst_base = hk_image_base_address(dst, p);
            if (!src_base || !dst_base || span_count >= ARRAY_SIZE(spans))
               return false;
            spans[span_count++] = (struct raw_span){
               .src_addr = src_base,
               .dst_addr = dst_base,
               .size = sl->size_B,
               .plane = p,
            };
         }
      } else {
         /* Partial mip or layer subset copy on identical mipmapped 2D images:
          * copy each whole mip level body span and (when allocated) its
          * cacheline-aligned compression metadata span directly. */
         if (src->vk.image_type != VK_IMAGE_TYPE_2D)
            return false;

         for (uint32_t r = 0; r < info->regionCount; ++r) {
            const VkImageCopy2 *region = &info->pRegions[r];
            const uint32_t level = region->srcSubresource.mipLevel;
            const uint32_t src_layers = vk_image_subresource_layer_count(
               &src->vk, &region->srcSubresource);
            struct hk_g17p_copy_aspect_plan aspects;
            ASSERTED const bool ok = hk_g17p_copy_aspect_plan(
               region->srcSubresource.aspectMask,
               region->dstSubresource.aspectMask, &aspects);
            assert(ok);

            for (unsigned a = 0; a < aspects.count; ++a) {
               const uint8_t p = hk_image_aspects_to_plane(src, aspects.src[a]);
               const struct ail_layout *sl = &src->planes[p].layout;
               const struct ail_layout *dl = &dst->planes[p].layout;
               if (!hk_ail_layouts_identical_gpu(sl, dl))
                  return false;
               if (sl->compressed && disallow_compressed)
                  return false;
               if (src->vk.array_layers > 1 && !sl->layer_stride_B)
                  return false;

               const uint64_t src_base = hk_image_base_address(src, p);
               const uint64_t dst_base = hk_image_base_address(dst, p);
               const uint64_t body_size = ail_get_level_size_B(sl, level);
               if (!src_base || !dst_base || !body_size)
                  return false;

               const bool level_compressed =
                  ail_is_level_allocated_compressed(sl, level);
               const uint64_t meta_size =
                  level_compressed ? hk_ail_level_metadata_size_B(sl, level)
                                   : 0;
               if (level_compressed &&
                   (!meta_size ||
                    (src->vk.array_layers > 1 &&
                     !sl->compression_layer_stride_B)))
                  return false;

               const unsigned per_layer = level_compressed ? 2u : 1u;
               if ((uint64_t)src_layers * per_layer >
                   ARRAY_SIZE(spans) - span_count)
                  return false;

               for (uint32_t k = 0; k < src_layers; ++k) {
                  const uint32_t sl_idx =
                     region->srcSubresource.baseArrayLayer + k;
                  const uint32_t dl_idx =
                     region->dstSubresource.baseArrayLayer + k;
                  spans[span_count++] = (struct raw_span){
                     .src_addr = src_base + ail_get_layer_level_B(sl, sl_idx, level),
                     .dst_addr = dst_base + ail_get_layer_level_B(dl, dl_idx, level),
                     .size = body_size,
                     .plane = p,
                  };
                  if (level_compressed) {
                     spans[span_count++] = (struct raw_span){
                        .src_addr =
                           src_base + sl->metadata_offset_B +
                           (uint64_t)sl_idx * sl->compression_layer_stride_B +
                           sl->level_offsets_compressed_B[level],
                        .dst_addr =
                           dst_base + dl->metadata_offset_B +
                           (uint64_t)dl_idx * dl->compression_layer_stride_B +
                           dl->level_offsets_compressed_B[level],
                        .size = meta_size,
                        .plane = p,
                     };
                  }
               }
            }
         }
      }
   }

   if (span_count == 0)
      return false;

   /* Reject any partial VA overlap between sources and destinations, as well as
    * overlapping destinations across distinct spans (which may execute
    * concurrently in hk_copy_batch). */
   for (unsigned i = 0; i < span_count; ++i) {
      for (unsigned j = 0; j < span_count; ++j) {
         if (i != j &&
             spans[i].dst_addr < spans[j].dst_addr + spans[j].size &&
             spans[j].dst_addr < spans[i].dst_addr + spans[i].size)
            return false;
         if (spans[i].src_addr == spans[j].dst_addr &&
             spans[i].size == spans[j].size && i == j)
            continue;
         if (spans[i].src_addr < spans[j].dst_addr + spans[j].size &&
             spans[j].dst_addr < spans[i].src_addr + spans[i].size)
            return false;
      }
   }

   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
   struct drm_asahi_attachment att_spans[2 * HK_MAX_PLANES];
   uint32_t att_count = 0;
   uint8_t planned_planes = 0;
   for (unsigned i = 0; i < span_count; ++i) {
      if (spans[i].src_addr != spans[i].dst_addr)
         planned_planes |= BITFIELD_BIT(spans[i].plane);
   }
   u_foreach_bit(p, planned_planes) {
      att_spans[att_count++] = (struct drm_asahi_attachment){
         .pointer = hk_image_base_address(src, p),
         .size = src->planes[p].layout.size_B,
      };
      att_spans[att_count++] = (struct drm_asahi_attachment){
         .pointer = hk_image_base_address(dst, p),
         .size = dst->planes[p].layout.size_B,
      };
   }
   hk_meta_reserve_compute_attachments(cmd, att_spans, att_count);
   struct hk_copy_batch batch = {0};
   uint8_t batch_planes = 0;
   for (unsigned i = 0; i < span_count; ++i) {
      if (spans[i].src_addr == spans[i].dst_addr)
         continue;
      const uint8_t p = spans[i].plane;
      /* Large full-plane spans (e.g. D32 16 MiB + S8 4 MiB) saturate the GPU
       * on their own and are copied individually. */
      if (spans[i].size >= (1u << 20)) {
         if (batch.count) {
            hk_copy_batch_flush(cmd, &batch);
            u_foreach_bit(bp, batch_planes) {
               hk_meta_record_compute_attachment_pair(
                  cmd, hk_image_base_address(src, bp),
                  src->planes[bp].layout.size_B, hk_image_base_address(dst, bp),
                  dst->planes[bp].layout.size_B);
            }
            batch_planes = 0;
         }
         hk_meta_reserve_compute_attachment_pair(
            cmd, hk_image_base_address(src, p), src->planes[p].layout.size_B,
            hk_image_base_address(dst, p), dst->planes[p].layout.size_B);
         if (spans[i].src_addr != hk_image_base_address(src, p) ||
             spans[i].dst_addr != hk_image_base_address(dst, p) ||
             spans[i].size != src->planes[p].layout.size_B ||
             !hk_copy_solid_tiles(cmd, src, dst, p)) {
            vk_meta_copy_buffer_addresses(&cmd->vk, &dev->meta,
                                          spans[i].src_addr, spans[i].dst_addr,
                                          spans[i].size);
         }
         hk_meta_record_compute_attachment_pair(
            cmd, hk_image_base_address(src, p), src->planes[p].layout.size_B,
            hk_image_base_address(dst, p), dst->planes[p].layout.size_B);
      } else {
         const uint32_t prev_count = batch.count;
         hk_copy_batch_add(cmd, &batch, spans[i].src_addr, spans[i].dst_addr,
                           spans[i].size);
         if (prev_count && batch.count <= prev_count) {
            u_foreach_bit(bp, batch_planes) {
               hk_meta_record_compute_attachment_pair(
                  cmd, hk_image_base_address(src, bp),
                  src->planes[bp].layout.size_B, hk_image_base_address(dst, bp),
                  dst->planes[bp].layout.size_B);
            }
            batch_planes = 0;
         }
         batch_planes |= BITFIELD_BIT(p);
      }
   }
   if (batch.count) {
      hk_copy_batch_flush(cmd, &batch);
      u_foreach_bit(bp, batch_planes) {
         hk_meta_record_compute_attachment_pair(
            cmd, hk_image_base_address(src, bp), src->planes[bp].layout.size_B,
            hk_image_base_address(dst, bp), dst->planes[bp].layout.size_B);
      }
   }
   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
   if (dst->g17p_storage_decomp) {
      for (uint32_t r = 0; r < info->regionCount; ++r) {
         const VkImageCopy2 *region = &info->pRegions[r];
         const uint32_t layers = vk_image_subresource_layer_count(
            &dst->vk, &region->dstSubresource);
         hk_g17p_storage_cmd_mark_dirty(
            cmd, dst, region->dstSubresource.mipLevel, 1,
            region->dstSubresource.baseArrayLayer, layers);
      }
   }
   return true;
}

static void
hk_m5_r11_staged_barrier(struct hk_cmd_buffer *cmd,
                         VkPipelineStageFlags2 src_stage,
                         VkAccessFlags2 src_access,
                         VkPipelineStageFlags2 dst_stage,
                         VkAccessFlags2 dst_access)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const VkMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .srcAccessMask = src_access,
      .dstStageMask = dst_stage,
      .dstAccessMask = dst_access,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &barrier,
   };
   dev->vk.dispatch_table.CmdPipelineBarrier2(
      vk_command_buffer_to_handle(&cmd->vk), &dep);
}

struct hk_m5_r11_staged_region_plan {
   struct hk_g17p_image_copy_element_plan el;
   uint32_t src_block_w;
   uint32_t src_block_h;
   uint32_t dst_block_w;
   uint32_t dst_block_h;
   uint32_t src_w_px;
   uint32_t src_h_px;
   uint32_t dst_w_px;
   uint32_t dst_h_px;
   uint32_t src_slices;
   uint32_t dst_slices;
   uint64_t row_B;
   uint32_t chunk_h_el;
   uint32_t batch_slices;
   uint64_t need_B;
};

static bool
hk_m5_r11_staged_plan_region(struct hk_device *dev, const struct hk_image *src,
                             const struct hk_image *dst,
                             const VkImageCopy2 *region, uint64_t max_stage_B,
                             uint32_t max_batch_slices,
                             struct hk_m5_r11_staged_region_plan *out)
{
   uint8_t src_plane, dst_plane;
   VkFormat src_fmt, dst_fmt;
   if (!util_is_power_of_two_nonzero(region->srcSubresource.aspectMask) ||
       !util_is_power_of_two_nonzero(region->dstSubresource.aspectMask) ||
       region->srcSubresource.mipLevel >= src->vk.mip_levels ||
       region->dstSubresource.mipLevel >= dst->vk.mip_levels ||
       !hk_g17p_buffer_upload_plane(src, region->srcSubresource.aspectMask,
                                    &src_plane, &src_fmt) ||
       !hk_g17p_buffer_upload_plane(dst, region->dstSubresource.aspectMask,
                                    &dst_plane, &dst_fmt))
      return false;

   struct hk_g17p_image_copy_element_plan el;
   if (!hk_g17p_image_copy_element_plan(src_fmt, dst_fmt, region, &el) ||
       el.block_size_B != 4)
      return false;

   const uint32_t src_bw = vk_format_get_blockwidth(src_fmt);
   const uint32_t src_bh = vk_format_get_blockheight(src_fmt);
   const uint32_t dst_bw = vk_format_get_blockwidth(dst_fmt);
   const uint32_t dst_bh = vk_format_get_blockheight(dst_fmt);
   const uint32_t src_x = (uint32_t)region->srcOffset.x;
   const uint32_t src_y = (uint32_t)region->srcOffset.y;
   const uint32_t dst_x = (uint32_t)region->dstOffset.x;
   const uint32_t dst_y = (uint32_t)region->dstOffset.y;
   if ((src_x % src_bw) || (src_y % src_bh) ||
       (dst_x % dst_bw) || (dst_y % dst_bh))
      return false;

   const struct ail_layout *src_layout = &src->planes[src_plane].layout;
   const struct ail_layout *dst_layout = &dst->planes[dst_plane].layout;
   const uint32_t src_mip_w =
      u_minify(src_layout->width_px, region->srcSubresource.mipLevel);
   const uint32_t src_mip_h =
      u_minify(src_layout->height_px, region->srcSubresource.mipLevel);
   const uint32_t dst_mip_w =
      u_minify(dst_layout->width_px, region->dstSubresource.mipLevel);
   const uint32_t dst_mip_h =
      u_minify(dst_layout->height_px, region->dstSubresource.mipLevel);
   if (src_x >= src_mip_w || src_y >= src_mip_h ||
       region->extent.width > src_mip_w - src_x ||
       region->extent.height > src_mip_h - src_y ||
       dst_x >= dst_mip_w || dst_y >= dst_mip_h)
      return false;

   const uint32_t dst_w_px = (uint32_t)MIN2((uint64_t)el.width_el * dst_bw,
                                            (uint64_t)(dst_mip_w - dst_x));
   const uint32_t dst_h_px = (uint32_t)MIN2((uint64_t)el.height_el * dst_bh,
                                            (uint64_t)(dst_mip_h - dst_y));
   if (DIV_ROUND_UP(dst_w_px, dst_bw) != el.width_el ||
       DIV_ROUND_UP(dst_h_px, dst_bh) != el.height_el)
      return false;

   const uint32_t src_slices =
      src->vk.image_type == VK_IMAGE_TYPE_3D
         ? region->extent.depth
         : vk_image_subresource_layer_count(&src->vk, &region->srcSubresource);
   const uint32_t dst_slices =
      dst->vk.image_type == VK_IMAGE_TYPE_3D
         ? region->extent.depth
         : vk_image_subresource_layer_count(&dst->vk, &region->dstSubresource);
   VkImageCopy2 last;
   if (!src_slices ||
       !hk_g17p_image_copy_slice(dev->dev.chip, src->vk.image_type,
                                 dst->vk.image_type, src_slices, dst_slices,
                                 region, src_slices - 1, &last))
      return false;

   const uint64_t row_B = (uint64_t)el.width_el * 4u;
   if (row_B == 0 || row_B > UINT32_MAX)
      return false;

   uint32_t chunk_h_el = el.height_el;
   uint32_t batch_slices = 1;
   if (row_B <= max_stage_B / el.height_el) {
      const uint64_t slice_B = align64(row_B * el.height_el, 16);
      batch_slices = MIN2(MIN2(src_slices, max_batch_slices),
                          (uint32_t)MAX2(1ull, max_stage_B / slice_B));
   } else {
      uint32_t rows_el = (uint32_t)MAX2(1ull, max_stage_B / row_B);
      if (rows_el >= 16)
         rows_el &= ~15u;
      chunk_h_el = MIN2(el.height_el, rows_el);
   }

   const uint64_t strip_stride_B = align64(row_B * chunk_h_el, 16);
   const uint64_t need_B = (uint64_t)batch_slices * strip_stride_B;
   if (need_B > UINT32_MAX)
      return false;

   *out = (struct hk_m5_r11_staged_region_plan){
      .el = el,
      .src_block_w = src_bw,
      .src_block_h = src_bh,
      .dst_block_w = dst_bw,
      .dst_block_h = dst_bh,
      .src_w_px = region->extent.width,
      .src_h_px = region->extent.height,
      .dst_w_px = dst_w_px,
      .dst_h_px = dst_h_px,
      .src_slices = src_slices,
      .dst_slices = dst_slices,
      .row_B = row_B,
      .chunk_h_el = chunk_h_el,
      .batch_slices = batch_slices,
      .need_B = need_B,
   };
   return true;
}

/*
 * Packed-word staging fallback for compressed M5 B10G11R11 image copies that
 * hk_m5_copy_compressed_r11_image() declines (for example, copies into a
 * size-compatible compressed 3D RGBA8 destination or between 1x1 B10G11R11 and
 * 2x1 packed 4:2:2 formats). Size and partition each region in 4-byte elements
 * via hk_g17p_image_copy_element_plan() and issue the per-endpoint
 * ImageToBuffer and BufferToImage copies in each endpoint's native texel
 * coordinates, avoiding the graphics meta fallback that samples B10G11R11 as
 * float and repacks with a NaN-dropping clamp.
 */
static bool
hk_m5_copy_compressed_r11_image_staged(struct hk_cmd_buffer *cmd,
                                       struct hk_image *src,
                                       struct hk_image *dst,
                                       const VkCopyImageInfo2 *info)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!(hk_m5_is_compressed_r11(src) || hk_m5_is_compressed_r11(dst)) ||
       info->regionCount == 0 || src->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       dst->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       !hk_g17p_transfer_src_layout_supported(info->srcImageLayout) ||
       !hk_g17p_transfer_dst_layout_supported(info->dstImageLayout))
      return false;

   const uint64_t max_stage_B = 4u << 20;
   const uint32_t max_batch_slices = 64;
   uint64_t buf_size = 0;

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      struct hk_m5_r11_staged_region_plan plan;
      if (!hk_m5_r11_staged_plan_region(dev, src, dst, &info->pRegions[r],
                                        max_stage_B, max_batch_slices, &plan))
         return false;
      buf_size = MAX2(buf_size, plan.need_B);
   }

   if (buf_size == 0)
      return false;

   const VkBufferCreateInfo tmp_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = buf_size,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      .queueFamilyIndexCount = 1,
      .pQueueFamilyIndices = &cmd->vk.pool->queue_family_index,
   };
   VkBuffer tmp_buf;
   VkResult result =
      vk_meta_create_buffer(&cmd->vk, &dev->meta, &tmp_info, &tmp_buf);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return true;
   }
   void *tmp_map;
   result = dev->meta.cmd_bind_map_buffer(&cmd->vk, &dev->meta, tmp_buf,
                                          &tmp_map);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return true;
   }
   (void)tmp_map;

   VkCommandBuffer handle = vk_command_buffer_to_handle(&cmd->vk);
   bool used_buf = false;

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkImageCopy2 *region = &info->pRegions[r];
      struct hk_m5_r11_staged_region_plan plan;
      ASSERTED const bool planned = hk_m5_r11_staged_plan_region(
         dev, src, dst, region, max_stage_B, max_batch_slices, &plan);
      assert(planned);

      for (uint32_t s = 0; s < plan.src_slices; s += plan.batch_slices) {
         const uint32_t cur_batch =
            MIN2(plan.batch_slices, plan.src_slices - s);
         for (uint32_t y_el = 0; y_el < plan.el.height_el;
              y_el += plan.chunk_h_el) {
            const uint32_t strip_h_el =
               MIN2(plan.chunk_h_el, plan.el.height_el - y_el);
            const uint64_t strip_B = align64(plan.row_B * strip_h_el, 16);
            const uint32_t src_y_off_px = y_el * plan.src_block_h;
            const uint32_t dst_y_off_px = y_el * plan.dst_block_h;
            const uint32_t src_strip_h_px = (uint32_t)MIN2(
               (uint64_t)strip_h_el * plan.src_block_h,
               (uint64_t)(plan.src_h_px - src_y_off_px));
            const uint32_t dst_strip_h_px = (uint32_t)MIN2(
               (uint64_t)strip_h_el * plan.dst_block_h,
               (uint64_t)(plan.dst_h_px - dst_y_off_px));

            if (used_buf) {
               hk_m5_r11_staged_barrier(
                  cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                  VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                  VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
            }

            VkBufferImageCopy2 src_copies[64];
            VkBufferImageCopy2 dst_copies[64];
            for (uint32_t b = 0; b < cur_batch; ++b) {
               VkImageCopy2 one;
               ASSERTED const bool sliced = hk_g17p_image_copy_slice(
                  dev->dev.chip, src->vk.image_type, dst->vk.image_type,
                  plan.src_slices, plan.dst_slices, region, s + b, &one);
               assert(sliced);

               src_copies[b] = (VkBufferImageCopy2){
                  .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
                  .bufferOffset = (uint64_t)b * strip_B,
                  .imageSubresource = one.srcSubresource,
                  .imageOffset = {one.srcOffset.x,
                                  one.srcOffset.y + (int32_t)src_y_off_px,
                                  one.srcOffset.z},
                  .imageExtent = {plan.src_w_px, src_strip_h_px, 1},
               };
               dst_copies[b] = (VkBufferImageCopy2){
                  .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
                  .bufferOffset = (uint64_t)b * strip_B,
                  .imageSubresource = one.dstSubresource,
                  .imageOffset = {one.dstOffset.x,
                                  one.dstOffset.y + (int32_t)dst_y_off_px,
                                  one.dstOffset.z},
                  .imageExtent = {plan.dst_w_px, dst_strip_h_px, 1},
               };
            }

            const VkCopyImageToBufferInfo2 c2b = {
               .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
               .srcImage = info->srcImage,
               .srcImageLayout = info->srcImageLayout,
               .dstBuffer = tmp_buf,
               .regionCount = cur_batch,
               .pRegions = src_copies,
            };
            hk_xfer_copyimagetobuffer2(handle, &c2b);
            if (vk_command_buffer_has_error(&cmd->vk))
               return true;

            hk_m5_r11_staged_barrier(
               cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
               VK_ACCESS_2_MEMORY_WRITE_BIT,
               VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
               VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);

            const VkCopyBufferToImageInfo2 b2i = {
               .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
               .srcBuffer = tmp_buf,
               .dstImage = info->dstImage,
               .dstImageLayout = info->dstImageLayout,
               .regionCount = cur_batch,
               .pRegions = dst_copies,
            };
            hk_xfer_copybuffertoimage2(handle, &b2i);
            if (vk_command_buffer_has_error(&cmd->vk))
               return true;

            used_buf = true;
         }
      }
   }

   return true;
}

static void
hk_xfer_copyimage2(VkCommandBuffer commandBuffer,
                 const VkCopyImageInfo2 *pCopyImageInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_image, src_image, pCopyImageInfo->srcImage);
   VK_FROM_HANDLE(hk_image, dst_image, pCopyImageInfo->dstImage);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (hk_agx3_copy_identical_image(cmd, src_image, dst_image, pCopyImageInfo))
      return;

   if ((agx_chip_agx3_path(dev->dev.chip) ||
        agx_chip_is_agx2(dev->dev.chip)) &&
       (hk_m5_copy_compressed_r11_image(cmd, src_image, dst_image,
                                        pCopyImageInfo) ||
        hk_m5_copy_compressed_r11_image_staged(cmd, src_image, dst_image,
                                               pCopyImageInfo)))
      return;

   if (hk_agx3_gen10_copy_compressed_image_supported(
          cmd, src_image, dst_image, pCopyImageInfo)) {
      struct hk_meta_save save;
      hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      hk_agx3_gen10_copy_compressed_image(cmd, src_image, dst_image,
                                          pCopyImageInfo);
      hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      return;
   }

   if (hk_g17p_block_copy_image_supported(
          dev, src_image, dst_image, pCopyImageInfo)) {
      struct hk_meta_save save;
      hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      hk_g17p_block_copy_image(cmd, src_image, dst_image, pCopyImageInfo);
      hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      return;
   }

   /* VkCmdCopyImage preserves the source bits; compatible source and
    * destination formats do not imply a format conversion.  The element
    * planner checks their block sizes, so prefer the raw tiled copier for
    * every eligible G17P single-sample colour copy, not only block-compressed
    * formats. */
   if (hk_g17p_raw_image_copy_supported(
          dev, src_image, dst_image, pCopyImageInfo)) {
      struct hk_meta_save save;
      hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      hk_g17p_copy_raw_image(cmd, src_image, dst_image, pCopyImageInfo);
      hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      return;
   }

   if (hk_g17p_comp_src_copy_supported(
          dev, src_image, dst_image, pCopyImageInfo)) {
      struct hk_meta_save save;
      hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      hk_g17p_copy_comp_src_image(cmd, src_image, dst_image, pCopyImageInfo);
      hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      return;
   }
   /* G17P copies through its native tile renderer, as buffer uploads do.
    * The common meta path preserves partial rectangles, layers and format
    * reinterpretation without the AGX2 compute imageblock protocol. */
   bool gfx = agx_chip_agx3_path(dev->dev.chip) || /* see the upload above */
              hk_copy_requires_gfx(dst_image);
   if (gfx && agx_compute_only(&dev->dev)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   VkPipelineBindPoint bind_point = hk_bind_point(gfx);

   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, bind_point);

   if (gfx) {
      const bool native = agx_chip_agx3_path(dev->dev.chip);
      /* Both sides of a depth/stencil copy use the same views: per-plane
       * aliases when either depth plane is compressed. */
      const bool zs_planes =
         agx_chip_hal300_path(dev->dev.chip) ||
         (hk_split_depth_stencil(src_image->vk.format) &&
          (src_image->planes[0].layout.compressed ||
           dst_image->planes[0].layout.compressed));
      struct vk_meta_copy_image_properties src_props =
         hk_meta_copy_get_image_properties(src_image, dev, native, zs_planes);
      struct vk_meta_copy_image_properties dst_props =
         hk_meta_copy_get_image_properties(dst_image, dev, native, zs_planes);

      const bool compressed_depth_array = agx_chip_hal300_path(dev->dev.chip) &&
         vk_format_is_depth_or_stencil(dst_image->vk.format) &&
         dst_image->vk.array_layers > 1 && dst_image->planes[0].layout.compressed;
      /* A region between a 2D array and a 3D image (the copier above takes
       * neither when one of them is compressed) is one layered meta draw
       * otherwise, which on M5 returns every layer past the first wrong
       * (dEQP-VK.api.copy_and_blit.core.image_to_image.3d_images.2d_to_3d_whole);
       * one draw per slice is exact. */
      const bool array_to_volume = agx_chip_agx3_path(dev->dev.chip) &&
         (src_image->vk.image_type == VK_IMAGE_TYPE_3D) !=
            (dst_image->vk.image_type == VK_IMAGE_TYPE_3D);
      if (agx_chip_native_agx3(dev->dev.chip) || compressed_depth_array ||
          array_to_volume) {
         /* The qualified HAL200 BG/EOT contract is single-layer.  Preserve
          * arbitrary mip and rectangle selection while expanding array and
          * 3D regions into per-slice native meta draws. */
         for (uint32_t r = 0; r < pCopyImageInfo->regionCount; ++r) {
            const VkImageCopy2 *region = &pCopyImageInfo->pRegions[r];
            const uint32_t src_slices =
               src_image->vk.image_type == VK_IMAGE_TYPE_3D
                  ? region->extent.depth
                  : vk_image_subresource_layer_count(
                       &src_image->vk, &region->srcSubresource);
            const uint32_t dst_slices =
               dst_image->vk.image_type == VK_IMAGE_TYPE_3D
                  ? region->extent.depth
                  : vk_image_subresource_layer_count(
                       &dst_image->vk, &region->dstSubresource);

            for (uint32_t slice = 0; slice < src_slices; ++slice) {
               VkImageCopy2 one;
               if (!hk_g17p_image_copy_slice(
                      dev->dev.chip, src_image->vk.image_type,
                      dst_image->vk.image_type, src_slices, dst_slices,
                      region, slice, &one)) {
                  vk_command_buffer_set_error(&cmd->vk,
                                              VK_ERROR_FEATURE_NOT_PRESENT);
                  break;
               }

               VkCopyImageInfo2 info = *pCopyImageInfo;
               info.regionCount = 1;
               info.pRegions = &one;
               vk_meta_copy_image(&cmd->vk, &dev->meta, &info, &src_props,
                                  &dst_props, bind_point);
               if (vk_command_buffer_has_error(&cmd->vk))
                  break;
            }

            if (vk_command_buffer_has_error(&cmd->vk))
               break;
         }
      } else {
         vk_meta_copy_image(&cmd->vk, &dev->meta, pCopyImageInfo, &src_props,
                            &dst_props, bind_point);
      }
   } else {
      hk_meta_copy_image2(&cmd->vk, &dev->meta, pCopyImageInfo);
   }

   hk_meta_end(cmd, &save, bind_point);
}

static void
hk_g17p_fill_buffer_pbe(struct hk_cmd_buffer *cmd, VkBuffer buffer,
                        VkDeviceSize offset, VkDeviceSize size, uint32_t data,
                        const struct hk_native_pbe_descriptor *expected)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const uint32_t key = HK_META_OBJECT_KEY_G17P_BUFFER_FILL_PBE;
   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo desc_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   /* Alternate the sweep direction from one recorded fill to the next. When
    * consecutive fills cover the same lines, such as a buffer cleared or
    * filled again and again, each fill then starts on the lines the previous
    * one wrote last, which the system-level cache still holds: on the A18 Pro
    * that takes about 24 % off a repeated 64 MiB fill. Sweeping from the end
    * costs the same as from the start, so other fills see no difference. The
    * counter is the device's rather than the command buffer's so that fills
    * recorded one per command buffer alternate too. */
   const struct {
      uint32_t elements;
      uint32_t data;
      uint32_t reverse;
   } push = {size / 16, data, p_atomic_inc_return(&dev->g17p_fills) & 1};
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(push),
   };
   VkPipelineLayout layout;
   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, &desc_info, &push_range,
      &key, sizeof(key), &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   VkPipeline pipeline = vk_meta_lookup_pipeline(&dev->meta, &key, sizeof(key));
   if (pipeline == VK_NULL_HANDLE) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "hk-meta-fill-buffer-pbe");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_variable *image = nir_variable_create(
         b.shader, nir_var_image,
         glsl_image_type(GLSL_SAMPLER_DIM_BUF, false, GLSL_TYPE_UINT), "dest");
      image->data.descriptor_set = 0;
      image->data.binding = 0;
      image->data.image.format = PIPE_FORMAT_R32G32B32A32_UINT;
      image->data.access = ACCESS_NON_READABLE;
      nir_def *index = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *elements = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
      nir_def *value = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
      nir_def *reverse = nir_ine_imm(
         &b, nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8)), 0);
      nir_push_if(&b, nir_ult(&b, index, elements));
      nir_def *texel = nir_bcsel(
         &b, reverse, nir_isub(&b, nir_iadd_imm(&b, elements, -1), index),
         index);
      nir_image_deref_store(
         &b, &nir_build_deref_var(&b, image)->def, nir_pad_vec4(&b, texel),
         nir_imm_int(&b, 0), nir_replicate(&b, value, 4), nir_imm_int(&b, 0),
         .image_dim = GLSL_SAMPLER_DIM_BUF, .image_array = false,
         .format = PIPE_FORMAT_R32G32B32A32_UINT, .src_type = nir_type_uint32);
      nir_pop_if(&b, NULL);

      const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
         .nir = b.shader,
      };
      const VkComputePipelineCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = &nir_info,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .pName = "main",
         },
         .layout = layout,
      };
      result = vk_meta_create_compute_pipeline(
         &dev->vk, &dev->meta, &info, &key, sizeof(key), &pipeline);
      ralloc_free(b.shader);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return;
      }
   }

   /* The view is owned by this recording until its normal reset/destruction.
    * Its PBE addresses the original buffer; no image or alias is allocated. */
   const VkBufferViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
      .buffer = buffer,
      .format = VK_FORMAT_R32G32B32A32_UINT,
      .offset = offset,
      .range = size,
   };
   VkBufferView view;
   result = vk_meta_create_buffer_view(&cmd->vk, &dev->meta, &view_info, &view);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   /* CreateBufferView can represent a refused format with a null PBE.
    * Require the exact descriptor accepted by our existing codec preflight. */
   VK_FROM_HANDLE(hk_buffer_view, native_view, view);
   if (memcmp(&native_view->pbe, expected, sizeof(*expected)) != 0) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FORMAT_NOT_SUPPORTED);
      return;
   }

   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
      .pTexelBufferView = &view,
   };
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkCommandBuffer cb = vk_command_buffer_to_handle(&cmd->vk);
   disp->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   disp->CmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                layout, 0, 1, &write);
   disp->CmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT,
                          0, sizeof(push), &push);
   disp->CmdDispatch(cb, DIV_ROUND_UP(push.elements, 64), 1, 1);
}

static void
hk_xfer_fill_buffer_global(struct hk_cmd_buffer *cmd, uint64_t address,
                           VkDeviceSize size, uint32_t data)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool was_global_store = cmd->state.xfer_global_store_recording;
   const bool was_overlap = hk_xfer_overlap_begin(
      cmd, &(struct hk_xfer_range){0, 0, address, address + size});
   cmd->state.xfer_global_store_recording = true;
   vk_meta_fill_buffer_addr(&cmd->vk, &dev->meta, address, size, data);
   cmd->state.xfer_global_store_recording = was_global_store;
   hk_xfer_overlap_end(cmd, was_overlap);
}

static void
hk_xfer_fillbuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                 VkDeviceSize dstOffset, VkDeviceSize dstRange, uint32_t data)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_buffer, buffer, dstBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (agx_chip_agx3_path(dev->dev.chip)) {
      /* VK_WHOLE_SIZE fills only complete 32-bit words. */
      VkDeviceSize size =
         vk_buffer_range(&buffer->vk, dstOffset, dstRange) & ~(VkDeviceSize)3;
      uint64_t address =
         vk_meta_buffer_address(&dev->vk, dstBuffer, dstOffset, dstRange);
      const bool was_xfer_upload = cmd->state.xfer_upload_recording;
      const bool was_one_address = cmd->state.xfer_one_address_recording;
      cmd->state.xfer_upload_recording = true;
      cmd->state.xfer_one_address_recording = hk_buffer_has_one_address(buffer);
      struct hk_meta_save save;
      hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      if (size)
         hk_meta_reserve_compute_attachment(cmd, address, size);

      /* Keep the PBE and generic stores on separate cache lines. Leave
       * complete texels in one dispatch. For 4-byte stores, count the full
       * request towards the threshold. The 8-byte fallback is faster near the
       * crossover, so require a full threshold of aligned data.
       */
      VkDeviceSize head = 0, bulk = size;
      VkDeviceSize minimum = HK_G17P_FILL_PBE_MIN_SIZE;
      if (size >= minimum && ((address | size) & 15) && !(address & 3) &&
          address && size <= UINT64_MAX - address) {
         head = align64(address, AIL_CACHELINE) - address;
         bulk = (size - head) & ~(VkDeviceSize)(AIL_CACHELINE - 1);
         if ((address | size) & 4)
            minimum = AIL_CACHELINE;
      }

      struct hk_native_pbe_descriptor pbe;
      if (hk_g17p_buffer_pbe_supported(dev, buffer, address + head,
                                       dstOffset + head, bulk, minimum, &pbe)) {
         if (head)
            hk_xfer_fill_buffer_global(cmd, address, head, data);
         hk_g17p_fill_buffer_pbe(cmd, dstBuffer, dstOffset + head, bulk, data,
                                 &pbe);
         if (size > head + bulk)
            hk_xfer_fill_buffer_global(cmd, address + head + bulk,
                                       size - head - bulk, data);
      } else {
         hk_xfer_fill_buffer_global(cmd, address, size, data);
      }
      hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      cmd->state.xfer_upload_recording = was_xfer_upload;
      cmd->state.xfer_one_address_recording = was_one_address;
      if (size && cmd->current_cs.cs) {
         hk_drm_attachment_set_add(&cmd->current_cs.cs->compute_attachments,
                                   address, size);
      }
      return;
   }

   size_t range = vk_buffer_range(&buffer->vk, dstOffset, dstRange);
   uint64_t addr =
      vk_meta_buffer_address(&dev->vk, dstBuffer, dstOffset, dstRange);

   struct hk_native_pbe_descriptor pbe;
   const VkDeviceSize pbe_size = range & ~(VkDeviceSize)3;
   if (hk_g17p_buffer_pbe_supported(dev, buffer, addr, dstOffset, pbe_size,
                                    HK_G17P_FILL_PBE_MIN_SIZE, &pbe)) {
      struct hk_meta_save save;
      hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      hk_meta_reserve_compute_attachment(cmd, addr, pbe_size);
      hk_g17p_fill_buffer_pbe(cmd, dstBuffer, dstOffset, pbe_size, data, &pbe);
      hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      if (cmd->current_cs.cs) {
         hk_drm_attachment_set_add(&cmd->current_cs.cs->compute_attachments,
                                   addr, pbe_size);
      }
      return;
   }

   const size_t fill_size = range & ~(size_t)3;
   if (!fill_size)
      return;

   const enum agx_barrier barrier = hk_meta_overlap_barrier(dev);
   const bool track_overlap =
      barrier == AGX_BARRIER_OVERLAP && fill_size <= UINT64_MAX - addr;
   const enum agx_barrier launch_barrier =
      track_overlap ? barrier : AGX_BARRIER_ALL;
   const bool was_global_store = cmd->state.xfer_global_store_recording;
   bool was_overlap = false;

   if (track_overlap) {
      was_overlap = hk_xfer_overlap_begin(
         cmd, &(struct hk_xfer_range){0, 0, addr, addr + fill_size});
   }
   cmd->state.xfer_global_store_recording = true;

   if (util_is_aligned(addr, 16) && util_is_aligned(fill_size, 16)) {
      uint64_t remaining = fill_size / 16;
      uint64_t chunk_addr = addr;
      while (remaining > 0) {
         const uint32_t chunk =
            (uint32_t)MIN2(remaining, (uint64_t)UINT32_MAX);
         libagx_fill_uint4(cmd, agx_2d(agx_fill_uint4_threads_x(chunk), 1),
                           launch_barrier, chunk_addr, 0, chunk, data, data,
                           data, data);
         chunk_addr += (uint64_t)chunk * 16;
         remaining -= chunk;
      }
   } else {
      libagx_fill(cmd, agx_1d(fill_size / 4), launch_barrier, addr, data);
   }

   cmd->state.xfer_global_store_recording = was_global_store;
   if (track_overlap)
      hk_xfer_overlap_end(cmd, was_overlap);
}

static void
hk_append_imm_write_dedup(struct hk_cs *cs, uint64_t addr, uint32_t value,
                          bool ordered)
{
   if (!cs->imm_writes.data)
      cs->imm_writes = UTIL_DYNARRAY_INIT;

   unsigned n =
      util_dynarray_num_elements(&cs->imm_writes, struct libagx_imm_write);

   /* Ordered batches (containing buffer markers) preserve exact submission
    * order across distinct addresses via libagx_write_u32s_ordered(), so only
    * coalesce back-to-back writes to the same address. Unordered 4B updates
    * deduplicate across the batch while small, then switch to the ordered
    * kernel to bound CPU scan cost without risking parallel write races. */
   if (ordered || n >= 64)
      cs->imm_writes_ordered = true;

   if (cs->imm_writes_ordered) {
      if (n > 0) {
         struct libagx_imm_write *last =
            util_dynarray_element(&cs->imm_writes, struct libagx_imm_write,
                                  n - 1);
         if (last->address == addr) {
            last->value = value;
            return;
         }
      }
   } else {
      util_dynarray_foreach(&cs->imm_writes, struct libagx_imm_write, w) {
         if (w->address == addr) {
            w->value = value;
            return;
         }
      }
   }
   struct libagx_imm_write imm = {.address = addr, .value = value};
   util_dynarray_append(&cs->imm_writes, imm);
}

static void
hk_xfer_updatebuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                   VkDeviceSize dstOffset, VkDeviceSize dstRange,
                   const void *pData)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_buffer, buffer, dstBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   size_t range = vk_buffer_range(&buffer->vk, dstOffset, dstRange);
   if (!range)
      return;

   if (hk_update_buffer_use_imm_writes(dstOffset, range)) {
      const bool saved_imm = cmd->state.imm_write_recording;
      cmd->state.imm_write_recording = true;
      struct hk_cs *cs =
         hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.cs, true);
      cmd->state.imm_write_recording = saved_imm;
      if (cs) {
         const uint64_t addr = hk_buffer_address_rw(buffer, dstOffset);
         const uint8_t *bytes = pData;
         const uint32_t words = (uint32_t)(range / sizeof(uint32_t));
         for (uint32_t w = 0; w < words; ++w) {
            uint32_t val;
            memcpy(&val, bytes + (size_t)w * sizeof(uint32_t), sizeof(val));
            hk_append_imm_write_dedup(
               cs, addr + (uint64_t)w * sizeof(uint32_t), val, false);
         }
         if (unlikely(hk_buffer_sparse_unmapped_dst(dev, buffer)))
            cs->imm_writes_sparse_dst = true;
         return;
      }
   }

   if (cmd->current_cs.cs && cmd->current_cs.cs->imm_writes.size)
      hk_dispatch_imm_writes(cmd, cmd->current_cs.cs);

   const uint64_t dst =
      vk_meta_buffer_address(&dev->vk, dstBuffer, dstOffset, dstRange);
   const uint64_t src = hk_pool_upload(cmd, pData, range, 16);
   if (!src) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_POOL_MEMORY);
      return;
   }

   if (agx_chip_agx3_path(dev->dev.chip)) {
      struct hk_meta_save save;
      hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      uint64_t bulk_size = 0, tail_size = 0;
      if (hk_update_buffer_split_bulk_tail(src, dst, range, &bulk_size,
                                           &tail_size)) {
         hk_xfer_copy_addresses(cmd, src, dst, bulk_size, true);
         hk_xfer_copy_addresses(cmd, src + bulk_size, dst + bulk_size,
                                tail_size, true);
      } else {
         hk_xfer_copy_addresses(cmd, src, dst, range, true);
      }
      hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      return;
   }

   hk_cmd_copy(cmd, dst, src, range);
}

void
hk_cmd_clear_attachments_emit(struct hk_cmd_buffer *cmd,
                              uint32_t filtered_count,
                              const VkClearAttachment *filtered,
                              uint32_t rect_count, const VkClearRect *rects)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   const VkImageAspectFlags active_zs =
      (hk_render_has_active_depth(render) ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) |
      (hk_render_has_active_stencil(render) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);

   if (cmd->used_gfx) {
      struct hk_rendering_state *r = &cmd->state.gfx.render;
      r->copy_1to1.valid = false;
      r->depth_fast_clear.valid = false;
      if (r->depth_covered_subrect) {
         r->depth_covered = false;
         r->depth_covered_subrect = false;
      }
      if (cmd->current_cs.gfx &&
          cmd->current_cs.gfx->cover_draw.depth_subrect) {
         cmd->current_cs.gfx->cover_draw.depth = false;
         cmd->current_cs.gfx->cover_draw.depth_subrect = false;
      }
   }
   if (unlikely(cmd->m5_superset.tracking))
      hk_m5_superset_clear(cmd);

   struct vk_meta_rendering_info render_info;
   hk_meta_init_render(cmd, &render_info);

   for (uint32_t i = 0; i < filtered_count; ++i) {
      const VkClearAttachment *att = &filtered[i];
      if (att->aspectMask & (VK_IMAGE_ASPECT_DEPTH_BIT |
                             VK_IMAGE_ASPECT_STENCIL_BIT))
         hk_g17p_note_depth_clear(cmd, att->aspectMask & active_zs);
      if (att->aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) {
         const uint8_t bit = BITFIELD_BIT(att->colorAttachment);
         cmd->state.gfx.render.color_written |= bit;
         cmd->state.gfx.render.color_tib_touched = true;
         if (!cmd->in_begin_rendering_clear && cmd->current_cs.gfx)
            cmd->current_cs.gfx->user_color_written_mask |= bit;
      }
   }

   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);

   /* Unlike transfer/meta operations, CmdClearAttachments is explicitly a
    * rendering command and remains inside an active conditional scope. The
    * clears that begin a pass are load operations, which no condition skips. */
   assert(!cmd->conditional_meta);
   cmd->conditional_meta = !cmd->in_begin_rendering_clear;
   cmd->in_clear_attachments = true;
   vk_meta_clear_attachments(&cmd->vk, &dev->meta, &render_info,
                             filtered_count, filtered, rect_count, rects);
   cmd->in_clear_attachments = false;
   cmd->conditional_meta = false;
   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdClearAttachments(VkCommandBuffer commandBuffer, uint32_t attachmentCount,
                       const VkClearAttachment *pAttachments,
                       uint32_t rectCount, const VkClearRect *pRects)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   if (!attachmentCount || !rectCount)
      return;

   cmd->state.pending_msaa_resolve.cs = NULL;
   cmd->state.pending_msaa_resolve.resolve_pass_active = false;

   if (unlikely(cmd->used_gfx && cmd->state.gfx.render.deferred_color_mask)) {
      const uint8_t dmask = cmd->state.gfx.render.deferred_color_mask;
      for (uint32_t i = 0; i < attachmentCount; ++i) {
         if ((pAttachments[i].aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) &&
             pAttachments[i].colorAttachment < HK_MAX_RTS &&
             (dmask & BITFIELD_BIT(pAttachments[i].colorAttachment))) {
            hk_fs2cs_flush_pending(cmd);
            cmd->state.gfx.render.copy_1to1.valid = false;
            if (unlikely(cmd->m5_superset.tracking))
               hk_m5_superset_clear(cmd);
            hk_m5_materialize_deferred_colors(cmd, NULL);
            break;
         }
      }
   }

   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   const VkImageAspectFlags active_zs =
      (hk_render_has_active_depth(render) ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) |
      (hk_render_has_active_stencil(render) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);

   VkClearAttachment filtered_stack[HK_MAX_RTS + 2];
   VkClearAttachment *filtered = filtered_stack;
   if (attachmentCount > ARRAY_SIZE(filtered_stack)) {
      filtered = malloc(attachmentCount * sizeof(*filtered));
      if (!filtered) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
   }
   uint32_t filtered_count = 0;
   for (uint32_t i = 0; i < attachmentCount; ++i) {
      VkClearAttachment att = pAttachments[i];
      if (att.aspectMask & (VK_IMAGE_ASPECT_DEPTH_BIT |
                            VK_IMAGE_ASPECT_STENCIL_BIT)) {
         att.aspectMask &= ~(VK_IMAGE_ASPECT_DEPTH_BIT |
                             VK_IMAGE_ASPECT_STENCIL_BIT) | active_zs;
      }
      if (att.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) {
         const int tile_slot =
            hk_render_api_to_tile_slot(render, att.colorAttachment);
         if (tile_slot < 0)
            att.aspectMask &= ~VK_IMAGE_ASPECT_COLOR_BIT;
         else
            att.colorAttachment = (uint32_t)tile_slot;
      }
      if (!att.aspectMask)
         continue;
      filtered[filtered_count++] = att;
   }

   if (!filtered_count) {
      if (filtered != filtered_stack)
         free(filtered);
      return;
   }

   if (hk_try_fold_clear_attachments(cmd, filtered_count, filtered, rectCount,
                                     pRects) ||
       hk_fs2cs_try_defer_clear(cmd, filtered_count, filtered, rectCount,
                                pRects)) {
      if (filtered != filtered_stack)
         free(filtered);
      return;
   }

   hk_fs2cs_flush_pending(cmd);
   hk_cmd_clear_attachments_emit(cmd, filtered_count, filtered, rectCount,
                                 pRects);
   if (filtered != filtered_stack)
      free(filtered);
}

/* Transfer entry points name their destination for the G17P transfer write
 * tracking (hk_sync_xfer_write in hk_sync.h). */
static void
hk_xfer_begin_image_with_src(struct hk_cmd_buffer *cmd, VkImage _dst,
                             VkImage _src)
{
   VK_FROM_HANDLE(hk_image, dst, _dst);
   uint64_t lo, hi;
   hk_image_va_range(dst, &lo, &hi);
   uint64_t bloom = hk_image_att_bloom_cmd(cmd, &dst->vk);
   if (_src != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(hk_image, src, _src);
      bloom |= hk_image_att_bloom_cmd(cmd, &src->vk);
   }
   hk_sync_xfer_begin_dst_bloom(cmd, lo, hi, false, bloom);
}

static void
hk_xfer_begin_image(struct hk_cmd_buffer *cmd, VkImage _image)
{
   hk_xfer_begin_image_with_src(cmd, _image, VK_NULL_HANDLE);
}

static void
hk_xfer_begin_buffer(struct hk_cmd_buffer *cmd, VkBuffer _buffer,
                     uint64_t lo_B, uint64_t hi_B)
{
   VK_FROM_HANDLE(hk_buffer, buffer, _buffer);
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const uint64_t base = vk_buffer_address(&buffer->vk, 0);
   /* A sparse buffer is also read through its shadow mapping. */
   const bool device_address =
      (buffer->vk.usage & VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT) ||
      buffer->va;
   const uint64_t img_bloom = hk_buffer_xfer_img_bloom(buffer);
   if (lo_B >= hi_B || lo_B >= buffer->vk.size) {
      hk_sync_xfer_begin_dst_bloom(cmd, 0, 0, device_address, img_bloom);
   } else {
      hk_sync_xfer_begin_dst_bloom(cmd, base + lo_B,
                                   base + MIN2(hi_B, buffer->vk.size),
                                   device_address, img_bloom);
   }
   cmd->sync.xfer_dst.sparse_unmapped_dst |=
      hk_buffer_sparse_unmapped_dst(dev, buffer);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBlitImage2(VkCommandBuffer commandBuffer,
                 const VkBlitImageInfo2 *pBlitImageInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);
   VK_FROM_HANDLE(hk_image, src, pBlitImageInfo->srcImage);
   VK_FROM_HANDLE(hk_image, dst, pBlitImageInfo->dstImage);
   hk_cmd_note_alias_fd_image(cmd, src);
   hk_cmd_note_alias_fd_image(cmd, dst);
   hk_cclear_note_image_non_att_use(cmd, src);
   hk_cclear_note_image_non_att_use(cmd, dst);
   const bool sparse_ro_dst = hk_image_is_sparse_ro_only(dst);
   const bool prev_sparse_ro_xfer = cmd->state.sparse_ro_xfer_write;
   if (unlikely(sparse_ro_dst))
      cmd->state.sparse_ro_xfer_write = true;

   /* Transfer stage: the streams recorded here belong to the transfer
    * class for every recorded dependency. */
   hk_xfer_begin_image_with_src(cmd, pBlitImageInfo->dstImage, pBlitImageInfo->srcImage);
   hk_xfer_blitimage2(commandBuffer, pBlitImageInfo);
   hk_sync_xfer_end(cmd);
   if (unlikely(sparse_ro_dst))
      hk_cmd_finish_sparse_ro_xfer_write(cmd, prev_sparse_ro_xfer);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdResolveImage2(VkCommandBuffer commandBuffer,
                    const VkResolveImageInfo2 *pResolveImageInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);

   /* Folded into the pass before it or not, the resolve is recorded here. */
   VK_FROM_HANDLE(hk_image, src, pResolveImageInfo->srcImage);
   VK_FROM_HANDLE(hk_image, dst, pResolveImageInfo->dstImage);
   hk_cmd_note_alias_fd_image(cmd, src);
   hk_cmd_note_alias_fd_image(cmd, dst);
   hk_cclear_note_image_non_att_use(cmd, src);
   hk_cclear_note_image_non_att_use(cmd, dst);
   hk_zclear_write_image(cmd, dst);
   hk_undef_contents_note_write(cmd, dst);

   if (hk_try_fold_msaa_resolve(cmd, pResolveImageInfo))
      return;

   const bool sparse_ro_dst = hk_image_is_sparse_ro_only(dst);
   const bool prev_sparse_ro_xfer = cmd->state.sparse_ro_xfer_write;
   if (unlikely(sparse_ro_dst))
      cmd->state.sparse_ro_xfer_write = true;

   /* Transfer stage: the streams recorded here belong to the transfer
    * class for every recorded dependency. */
   hk_xfer_begin_image_with_src(cmd, pResolveImageInfo->dstImage, pResolveImageInfo->srcImage);
   hk_xfer_resolveimage2(commandBuffer, pResolveImageInfo);
   hk_sync_xfer_end(cmd);
   if (unlikely(sparse_ro_dst))
      hk_cmd_finish_sparse_ro_xfer_write(cmd, prev_sparse_ro_xfer);
}

/* Queued buffer copies (hk_copy_pending).
 *
 * vkd3d-proton records one vkCmdCopyBuffer2 per D3D12 CopyBufferRegion, so a
 * frame can hold a hundred small copies in a row, each its own dispatch with
 * a fixed cost of ~1.5 us. Small regions of consecutive calls are queued in
 * the command buffer and dispatched together (hk_copy_batch) when a command
 * that is not such a copy is recorded: every command entry point that may
 * record work or a dependency drains the queue first, before it changes any
 * state (hk_copy_pending_drain()), as do vkEndCommandBuffer and
 * vkCmdExecuteCommands. A copy that does not queue drains it too, so copies
 * still run in the order they were recorded relative to every other command.
 *
 * A pipeline barrier whose stages are all transfer stages, with no image
 * barrier and no ownership transfer, orders transfers only among themselves.
 * The queue stays open across it: the barrier is recorded in place as usual
 * and orders everything before it, and a region that conflicts with a queued
 * one (hk_copy_batch_conflicts()) starts a new batch. When a batch that
 * crossed such a barrier is dispatched, a transfer-to-transfer barrier
 * follows it, so the copies it holds are ordered before every later transfer
 * as the application's barrier required. */
#define HK_COPY_QUEUE_MAX_SIZE (1u << 20)

bool
hk_copy_pending_barrier_keeps(const VkDependencyInfo *dep)
{
   return !dep->imageMemoryBarrierCount && hk_dependency_is_xfer_only(dep);
}

struct hk_qcopy_dst_capture
hk_qcopy_dst_capture_begin(struct hk_cmd_buffer *cmd, bool active)
{
   struct hk_qcopy_dst_capture cap = {.active = active};
   if (!active)
      return cap;

   cap.before_seq = cap.stop_seq = cmd->sync.next_seq;
   cap.cdm = cmd->current_cs.cs;
   cap.vdm = cmd->current_cs.gfx;
   if (cap.cdm) {
      cap.stop_seq = MIN2(cap.stop_seq, cap.cdm->sync.seq);
      cap.cdm_cmds = cap.cdm->stats.cmds;
      cap.imm_size = cap.cdm->imm_writes.size;
   }
   if (cap.vdm) {
      cap.stop_seq = MIN2(cap.stop_seq, cap.vdm->sync.seq);
      cap.vdm_cmds = cap.vdm->stats.cmds;
   }
   return cap;
}

void
hk_qcopy_dst_capture_note(struct hk_cmd_buffer *cmd,
                          const struct hk_qcopy_dst_capture *cap,
                          uint64_t addr, uint64_t size, bool untracked)
{
   if (!cap->active || (!size && !untracked))
      return;

   /* A raw-address upload can read the copy destination from a graphics
    * fallback. Track both newly created streams and work appended to an
    * already open stream on either engine. */
   list_for_each_entry_rev(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->sync.seq < cap->stop_seq)
         break;
      if (cs->sync.seq > cap->before_seq ||
          (cs == cap->cdm && (cs->stats.cmds != cap->cdm_cmds ||
                             cs->imm_writes.size != cap->imm_size)) ||
          (cs == cap->vdm && cs->stats.cmds != cap->vdm_cmds)) {
         if (untracked)
            cs->qcopy_dst_write_untracked = true;
         else
            hk_cs_note_qcopy_dst_write(cs, addr, size);
      }
   }
}

static void
hk_qcopy_dst_capture_mark_write(struct hk_cmd_buffer *cmd,
                                const struct hk_qcopy_dst_capture *cap)
{
   if (!cap->active)
      return;
   list_for_each_entry_rev(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->sync.seq < cap->stop_seq)
         break;
      if (cs->sync.seq > cap->before_seq ||
          (cs == cap->cdm && (cs->stats.cmds != cap->cdm_cmds ||
                             cs->imm_writes.size != cap->imm_size)) ||
          (cs == cap->vdm && cs->stats.cmds != cap->vdm_cmds)) {
         cs->qcopy_dst_has_write = true;
      }
   }
}

static inline bool
hk_buf_mark_qcopy_host_write(struct hk_device *dev, const struct hk_buffer *buf)
{
   if (!buf || (!buf->qcopy_dst_mem && !buf->raw_addr_wrapper))
      return false;
   if (!p_atomic_read_relaxed(&dev->has_timestamp_query_pool)) {
      if (hk_cdm_host_flush_needed(dev) && buf->qcopy_dst_mem &&
          !p_atomic_read_relaxed(
             &buf->qcopy_dst_mem->qcopy_unflushed_gpu_write))
         p_atomic_set(&buf->qcopy_dst_mem->qcopy_unflushed_gpu_write, true);
      return false;
   }
   return true;
}

static inline bool
hk_buffer_va_unknown_for_clear_hold(const struct hk_buffer *buf)
{
   return !buf ||
          (buf->vk.create_flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT) ||
          buf->va != NULL || buf->raw_addr_wrapper;
}

static void
hk_deferred_clears_hold_buffer_range(struct hk_cmd_buffer *cmd,
                                     const struct hk_buffer *buffer,
                                     uint64_t offset, uint64_t size, bool ro)
{
   if (hk_buffer_va_unknown_for_clear_hold(buffer)) {
      hk_deferred_clears_hold_buffer(cmd, 0, 1);
      return;
   }
   hk_deferred_clears_hold_buffer(cmd,
                                  ro ? hk_buffer_address_ro(buffer, offset)
                                     : hk_buffer_address_rw(buffer, offset),
                                  size);
}

static bool
hk_hoist_image_overlaps_va(const struct hk_image *image, uint64_t lo,
                           uint64_t hi)
{
   if (!image || hk_image_va_unknown_or_external(image) ||
       (image->vk.create_flags &
        (VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_SPARSE_BINDING_BIT)))
      return true;
   for (unsigned p = 0; p < image->plane_count; ++p) {
      const uint64_t base = image->planes[p].addr;
      const uint64_t size = image->planes[p].layout.size_B;
      uint64_t end;
      if (!base || !size || __builtin_add_overflow(base, size, &end))
         return true;
      if (lo < end && base < hi)
         return true;
   }
   return false;
}

static bool
hk_hoist_att_overlaps_va(const struct hk_attachment *att, uint64_t lo,
                         uint64_t hi)
{
   if (att->iview) {
      const struct hk_image *img =
         container_of(att->iview->vk.image, const struct hk_image, vk);
      if (hk_hoist_image_overlaps_va(img, lo, hi))
         return true;
   }
   if (att->resolve_iview) {
      const struct hk_image *img =
         container_of(att->resolve_iview->vk.image, const struct hk_image, vk);
      if (hk_hoist_image_overlaps_va(img, lo, hi))
         return true;
   }
   return false;
}

static bool
hk_hoist_buffer_not_image_aliased(struct hk_device *dev,
                                  const struct hk_buffer *buffer,
                                  uint64_t offset, uint64_t size)
{
   if (!buffer || !hk_buffer_has_one_address(buffer) ||
       !buffer->va_bind_tracked || !buffer->va_bind_mem ||
       (buffer->vk.create_flags &
        (VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
         VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT |
         VK_BUFFER_CREATE_SPARSE_ALIASED_BIT)) ||
       offset > buffer->vk.size || size > buffer->vk.size - offset)
      return false;
   if (!size)
      return true;

   struct hk_device_memory *mem = buffer->va_bind_mem;
   uint64_t hi;
   const uint64_t lo = buffer->va_bind_lo + offset;
   if (lo < buffer->va_bind_lo || __builtin_add_overflow(lo, size, &hi))
      return false;
   const struct uinterval units = hk_va_bind_units(lo, hi);

   simple_mtx_lock(&dev->image_va_binds_lock);
   bool shared = mem->image_va_binds_all_aliased;
   if (!shared) {
      uinterval_tree_foreach(struct hk_image, other, units,
                             &mem->image_va_binds, va_bind_node) {
         if (other->va_bind_lo < hi && lo < other->va_bind_hi) {
            shared = true;
            break;
         }
      }
   }
   simple_mtx_unlock(&dev->image_va_binds_lock);
   return !shared;
}

static bool
hk_copy_hoist_candidate_ok(const struct hk_cmd_buffer *cmd,
                           const struct hk_cs *a)
{
   struct hk_device *dev = hk_cmd_buffer_device((struct hk_cmd_buffer *)cmd);
   const struct hk_pass_merge_candidate *m = &cmd->pass_merge;
   if (!hk_pass_merge_supported(dev->dev.chip) || !m->valid || !a ||
       a != m->cs ||
       a->type != HK_CS_VDM || cmd->in_meta || cmd->sync.in_pass ||
       cmd->current_cs.gfx || cmd->current_cs.pre_gfx ||
       cmd->current_cs.post_gfx || cmd->state.oq_pending_render ||
       cmd->tiled_upload_pending.count || cmd->as_build_pending.infos.size ||
       cmd->sync.pending_start_ts.handle || cmd->sync.lead_ts.handle ||
       cmd->sync.lead_ts_vdm == a || cmd->sync.stamp_copy_count)
      return false;

   if (list_is_empty(&cmd->control_streams) ||
       list_last_entry(&cmd->control_streams, struct hk_cs, node) != a)
      return false;

   if (cmd->sync.next_seq != m->next_seq ||
       cmd->sync.epoch != m->sync_epoch ||
       cmd->current_cs.cs != m->open_cs ||
       (m->open_cs && m->open_cs->current != m->open_cs_current))
      return false;

   if (m->open_cs &&
       (m->open_cs->imm_writes.size || m->open_cs->pending_indirect.size ||
        m->open_cs->robust_index_pending.count ||
        m->open_cs->g17p_mesh_skip_pending.count ||
        m->open_cs->query_reset_pending))
      return false;

   if (a->sync.pre_count != 0 || a->timestamp.start.handle ||
       a->timestamp.end.handle || a->timestamp.vtx_end.handle ||
       hk_cs_end_alias_count(a) || a->oq_stamps.size || a->query_access ||
       a->query_access_untracked || a->query_access_ranges.size)
      return false;

   if (a->m5_shader_writes_memory || (a->sync.kind & HK_SYNC_GFX_MEM) ||
       m->render.m5_attachments_reach_memory ||
       m->render.m5_attachments_alias_image)
      return false;

   if (a->pass_merge_buf_reads_unsafe || a->stats.cmds == 0 ||
       a->pass_merge_buf_tracked_cmds != a->stats.cmds)
      return false;

   for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
      if (cmd->state.deferred_clear[i].vdm_cs != NULL)
         return false;
   }

   return true;
}

static bool
hk_hoist_va_disjoint_from_pass_and_state(const struct hk_cmd_buffer *cmd,
                                         const struct hk_cs *a, uint64_t lo,
                                         uint64_t hi, bool is_dst)
{
   if (lo >= hi)
      return true;

   if (is_dst) {
      for (unsigned i = 0; i < a->pass_merge_buf_read_count; ++i) {
         if (lo < a->pass_merge_buf_reads[i].hi &&
             a->pass_merge_buf_reads[i].lo < hi)
            return false;
      }
   }

   const struct hk_rendering_state *r = &cmd->pass_merge.render;
   for (uint32_t i = 0; i < r->color_att_count; ++i) {
      if (hk_hoist_att_overlaps_va(&r->color_att[i], lo, hi))
         return false;
   }
   if (hk_hoist_att_overlaps_va(&r->depth_att, lo, hi) ||
       hk_hoist_att_overlaps_va(&r->stencil_att, lo, hi))
      return false;

   if (cmd->state.pending_z_store.cs &&
       hk_hoist_image_overlaps_va(cmd->state.pending_z_store.image, lo, hi))
      return false;

   for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
      if (cmd->state.deferred_clear[i].vdm_cs != NULL ||
          hk_hoist_image_overlaps_va(cmd->state.deferred_clear[i].image, lo,
                                     hi))
         return false;
   }

   for (uint32_t i = 0; i < cmd->marker_pending.count; ++i) {
      const struct hk_marker_write *w = &cmd->marker_pending.writes[i];
      if (!w->buffer)
         return false;
      const uint64_t mlo = hk_buffer_address_rw(w->buffer, w->offset);
      uint64_t mhi;
      if (!mlo || __builtin_add_overflow(mlo, sizeof(uint32_t), &mhi))
         return false;
      if (lo < mhi && mlo < hi)
         return false;
   }

   return true;
}

static bool
hk_copy_buffer_can_hoist(struct hk_cmd_buffer *cmd,
                         const VkCopyBufferInfo2 *info)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_cs *a = cmd->pass_merge.cs;
   if (cmd->copy_pending.hoist_unsafe || !hk_copy_hoist_candidate_ok(cmd, a))
      return false;

   VK_FROM_HANDLE(hk_buffer, src_buf, info->srcBuffer);
   VK_FROM_HANDLE(hk_buffer, dst_buf, info->dstBuffer);
   if (!src_buf || !dst_buf || !hk_buffer_has_one_address(src_buf) ||
       !hk_buffer_has_one_address(dst_buf))
      return false;

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkBufferCopy2 *reg = &info->pRegions[r];
      if (reg->size > HK_COPY_QUEUE_MAX_SIZE)
         return false;
      if (!hk_hoist_buffer_not_image_aliased(dev, src_buf, reg->srcOffset,
                                             reg->size) ||
          !hk_hoist_buffer_not_image_aliased(dev, dst_buf, reg->dstOffset,
                                             reg->size))
         return false;
      if (!reg->size)
         continue;
      const uint64_t src_lo = hk_buffer_address_rw(src_buf, reg->srcOffset);
      const uint64_t dst_lo =
         vk_meta_buffer_address(&dev->vk, info->dstBuffer, reg->dstOffset,
                                reg->size);
      uint64_t src_hi, dst_hi;
      if (!src_lo || !dst_lo ||
          __builtin_add_overflow(src_lo, reg->size, &src_hi) ||
          __builtin_add_overflow(dst_lo, reg->size, &dst_hi))
         return false;
      if (!hk_hoist_va_disjoint_from_pass_and_state(cmd, a, src_lo, src_hi,
                                                    false) ||
          !hk_hoist_va_disjoint_from_pass_and_state(cmd, a, dst_lo, dst_hi,
                                                    true))
         return false;
   }

   return hk_copy_regions_alloc(cmd);
}

static bool
hk_update_buffer_can_hoist(struct hk_cmd_buffer *cmd,
                           const struct hk_buffer *dst_buf,
                           VkDeviceSize dstOffset, uint64_t range)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_cs *a = cmd->pass_merge.cs;
   if (!range || range > HK_COPY_QUEUE_MAX_SIZE ||
       cmd->copy_pending.hoist_unsafe || !hk_copy_hoist_candidate_ok(cmd, a))
      return false;

   if (!hk_hoist_buffer_not_image_aliased(dev, dst_buf, dstOffset, range))
      return false;

   const uint64_t dst_lo =
      vk_meta_buffer_address(&dev->vk, hk_buffer_to_handle((struct hk_buffer *)dst_buf),
                             dstOffset, range);
   uint64_t dst_hi;
   if (!dst_lo || __builtin_add_overflow(dst_lo, range, &dst_hi))
      return false;
   if (!hk_hoist_va_disjoint_from_pass_and_state(cmd, a, dst_lo, dst_hi, true))
      return false;

   return hk_copy_regions_alloc(cmd);
}

void
hk_copy_pending_flush(struct hk_cmd_buffer *cmd)
{
   struct hk_copy_pending pending = cmd->copy_pending;
   memset(&cmd->copy_pending, 0, sizeof(cmd->copy_pending));
   if (!pending.batch.count)
      return;

   perf_debug(cmd, "Queued buffer copies: %u regions in one dispatch%s",
              pending.batch.count,
              pending.crossed_barrier ? ", across a transfer barrier" : "");

   struct hk_cs *hoist_vdm = cmd->pass_merge.cs;
   bool can_hoist =
      !pending.hoist_unsafe && hk_copy_hoist_candidate_ok(cmd, hoist_vdm);
   if (can_hoist) {
      for (uint32_t i = 0; i < pending.batch.count; ++i) {
         const struct hk_copy_region *r = &cmd->copy_regions[i];
         if (!r->size)
            continue;
         uint64_t src_hi, dst_hi;
         if (!r->src || !r->dst ||
             __builtin_add_overflow(r->src, r->size, &src_hi) ||
             __builtin_add_overflow(r->dst, r->size, &dst_hi) ||
             !hk_hoist_va_disjoint_from_pass_and_state(cmd, hoist_vdm, r->src,
                                                       src_hi, false) ||
             !hk_hoist_va_disjoint_from_pass_and_state(cmd, hoist_vdm, r->dst,
                                                       dst_hi, true)) {
            can_hoist = false;
            break;
         }
      }
   }

   /* If markers stayed pending ahead of a copy batch that cannot hoist, write
    * them first so they remain in recording order. */
   if (!can_hoist && cmd->marker_pending.count)
      hk_marker_pending_drain(cmd);

   if (can_hoist && cmd->current_cs.cs)
      hk_cmd_buffer_end_compute(cmd);

   const bool hold_clears =
      cmd->state.deferred_clear_count || cmd->state.pending_z_store.cs ||
      cmd->state.pending_dual_store.cs;
   if (hold_clears) {
      for (uint32_t i = 0;
           i < pending.batch.count &&
           (cmd->state.deferred_clear_count || cmd->state.pending_z_store.cs ||
            cmd->state.pending_dual_store.cs);
           ++i) {
         const struct hk_copy_region *r = &cmd->copy_regions[i];
         hk_deferred_clears_hold_buffer(cmd, r->src, r->size);
         hk_deferred_clears_hold_buffer(cmd, r->dst, r->size);
      }
   }

   const bool track_qcopy =
      pending.qcopy_dst_count > 0 || pending.qcopy_dst_untracked;
   const bool qcopy_has_write = pending.qcopy_dst_has_write;
   const struct hk_qcopy_dst_capture qcap =
      hk_qcopy_dst_capture_begin(cmd, track_qcopy || qcopy_has_write);

   /* As hk_CmdCopyBuffer2() would for one call writing every destination. */
   hk_sync_xfer_begin_dst(cmd, pending.batch.dst_lo, pending.batch.dst_hi,
                          pending.device_address);
   const bool was_xfer_upload = cmd->state.xfer_upload_recording;
   cmd->state.xfer_upload_recording = true;
   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
   /* hk_copy_buffer_queue() takes only buffers with one address. */
   const bool was_one_address = cmd->state.xfer_one_address_recording;
   cmd->state.xfer_one_address_recording = true;
   pending.batch.overlap = true;
   hk_copy_batch_flush(cmd, &pending.batch);
   cmd->state.xfer_one_address_recording = was_one_address;
   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
   cmd->state.xfer_upload_recording = was_xfer_upload;
   hk_sync_xfer_end(cmd);
   if (hold_clears)
      cmd->state.deferred_clear_hold = false;

   if (track_qcopy) {
      if (pending.qcopy_dst_untracked) {
         hk_qcopy_dst_capture_note(cmd, &qcap, 0, 0, true);
      } else {
         for (unsigned i = 0; i < pending.qcopy_dst_count; ++i) {
            const struct hk_qcopy_dst_write *w = &pending.qcopy_dst_writes[i];
            hk_qcopy_dst_capture_note(cmd, &qcap, w->lo, w->hi - w->lo, false);
         }
      }
   }
   if (qcopy_has_write)
      hk_qcopy_dst_capture_mark_write(cmd, &qcap);

   if (can_hoist) {
      if (cmd->current_cs.cs && cmd->current_cs.cs->type == HK_CS_CDM) {
         struct hk_cs *cdm = cmd->current_cs.cs;
         struct hk_device *dev = hk_cmd_buffer_device(cmd);
         if (agx_chip_command_stream_generation(dev->dev.chip) ==
             AGX_CS_GENERATION_AGX2) {
            if (cdm->stats.cmds > 0 && cdm->current != cdm->strong_flush_end) {
               hk_ensure_cs_has_space(cmd, cdm, AGX_CDM_BARRIER_LENGTH);
               if (!vk_command_buffer_has_error(&cmd->vk))
                  hk_cdm_cache_flush(dev, cdm);
            }
         } else {
            const bool alias_scope = hk_cmd_alias_scope(cmd);
            if (hk_cdm_visibility_flush_needed(dev, cdm, alias_scope)) {
               hk_cdm_ensure_flush_space(cmd, cdm);
               if (!vk_command_buffer_has_error(&cmd->vk))
                  hk_cdm_visibility_flush(dev, cdm, alias_scope);
            }
            if (!alias_scope && !vk_command_buffer_has_error(&cmd->vk))
               hk_cdm_note_alias_site(cmd, cdm);
         }
         hk_cmd_buffer_end_compute(cmd);
      }

      const bool has_tail = hoist_vdm->node.next != &cmd->control_streams;
      bool all_cdm = has_tail && !vk_command_buffer_has_error(&cmd->vk) &&
                     !cmd->current_cs.cs;
      if (all_cdm) {
         for (struct list_head *n = hoist_vdm->node.next;
              n != &cmd->control_streams; n = n->next) {
            const struct hk_cs *cs = list_entry(n, struct hk_cs, node);
            if (cs->type != HK_CS_CDM) {
               all_cdm = false;
               break;
            }
         }
      }

      if (all_cdm) {
         while (hoist_vdm->node.next != &cmd->control_streams) {
            struct hk_cs *cdm =
               list_entry(hoist_vdm->node.next, struct hk_cs, node);
            hk_sync_hoist_cdm_before_vdm(cmd, hoist_vdm, cdm);
         }

         cmd->pass_merge.next_seq = cmd->sync.next_seq;
         cmd->pass_merge.sync_epoch = cmd->sync.epoch;
         cmd->pass_merge.open_cs = cmd->current_cs.cs;
         cmd->pass_merge.open_cs_current = NULL;
         hoist_vdm->intra_pack_valid = false;
         hoist_vdm->intra_pack_has_first = false;
         if (cmd->render_pack.head_stream == hoist_vdm) {
            cmd->render_pack.head = false;
            cmd->render_pack.head_open = false;
            cmd->render_pack.head_stream = NULL;
         }
         if (cmd->render_pack.tail_stream == hoist_vdm) {
            cmd->render_pack.tail = false;
            cmd->render_pack.tail_open = false;
            cmd->render_pack.tail_stream = NULL;
         }
      } else if (has_tail) {
         /* Unhoisted streams were emitted after hoist_vdm; drop pass-merge
          * candidacy and drain any markers that stayed pending ahead of the
          * copy so they do not stay stranded behind unhoisted work. */
         cmd->pass_merge.valid = false;
         if (cmd->marker_pending.count)
            hk_marker_pending_drain(cmd);
      }
   }

   if (pending.crossed_barrier) {
      const VkMemoryBarrier2 barrier = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
         .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
         .dstAccessMask =
            VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &barrier,
      };
      hk_CmdPipelineBarrier2(vk_command_buffer_to_handle(&cmd->vk), &dep);
   }
}

static void
hk_copy_pending_note_qcopy_dst(struct hk_copy_pending *p, uint64_t dst,
                               uint64_t size)
{
   if (!size || p->qcopy_dst_untracked)
      return;
   uint64_t new_lo = dst;
   uint64_t new_hi = dst + size < dst ? UINT64_MAX : dst + size;
   unsigned dst_idx = 0;
   bool merged = false;
   for (unsigned i = 0; i < p->qcopy_dst_count; ++i) {
      if (new_lo <= p->qcopy_dst_writes[i].hi &&
          p->qcopy_dst_writes[i].lo <= new_hi) {
         new_lo = MIN2(new_lo, p->qcopy_dst_writes[i].lo);
         new_hi = MAX2(new_hi, p->qcopy_dst_writes[i].hi);
         merged = true;
      } else {
         if (dst_idx != i)
            p->qcopy_dst_writes[dst_idx] = p->qcopy_dst_writes[i];
         dst_idx++;
      }
   }
   if (merged) {
      p->qcopy_dst_writes[dst_idx++] =
         (struct hk_qcopy_dst_write){.lo = new_lo, .hi = new_hi};
      p->qcopy_dst_count = dst_idx;
      return;
   }
   if (p->qcopy_dst_count >= ARRAY_SIZE(p->qcopy_dst_writes)) {
      p->qcopy_dst_untracked = true;
      p->qcopy_dst_count = 0;
      return;
   }
   p->qcopy_dst_writes[p->qcopy_dst_count++] = (struct hk_qcopy_dst_write){
      .lo = new_lo,
      .hi = new_hi,
   };
}

static void
hk_copy_pending_add(struct hk_cmd_buffer *cmd, uint64_t src, uint64_t dst,
                    uint64_t size, bool device_address, bool track_qcopy_dst,
                    bool track_qcopy_src)
{
   struct hk_copy_pending *p = &cmd->copy_pending;

   if (!size)
      return;
   if (!hk_copy_batch_fits(cmd, &p->batch, src, dst, size))
      hk_copy_pending_flush(cmd);

   p->device_address |= device_address;
   if (track_qcopy_dst)
      hk_copy_pending_note_qcopy_dst(p, dst, size);
   if (track_qcopy_src)
      hk_copy_pending_note_qcopy_dst(p, src, size);
   /* An empty batch takes any region of at most HK_COPY_QUEUE_MAX_SIZE
    * without dispatching, and hk_copy_batch_fits() was already checked above. */
   hk_copy_batch_append_unchecked(cmd, &p->batch, src, dst, size);
}

/* Queue the copy instead of dispatching it, if it is one small region
 * between ordinary buffers outside any other operation. The queue's conflict
 * check (hk_copy_batch_conflicts()) compares addresses, so it holds only
 * between buffers whose bytes have one GPU address. A call with several
 * regions keeps the region coalescing and the large-copy path of
 * hk_xfer_copybuffer2(). */
static bool
hk_copy_buffer_queue(struct hk_cmd_buffer *cmd, const VkCopyBufferInfo2 *info,
                     bool hoist_ok)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   VK_FROM_HANDLE(hk_buffer, src_buffer, info->srcBuffer);
   VK_FROM_HANDLE(hk_buffer, dst_buffer, info->dstBuffer);

   if (!hk_pass_merge_supported(dev->dev.chip) || cmd->in_meta ||
       (!hoist_ok && (cmd->state.deferred_clear_count ||
                      info->regionCount != 1)) ||
       !hk_buffer_has_one_address(src_buffer) ||
       !hk_buffer_has_one_address(dst_buffer) ||
       !hk_copy_regions_alloc(cmd))
      return false;

   for (uint32_t r = 0; r < info->regionCount; ++r) {
      if (info->pRegions[r].size > HK_COPY_QUEUE_MAX_SIZE)
         return false;
   }

   /* As hk_xfer_begin_buffer() */
   const bool device_address =
      (dst_buffer->vk.usage & VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT) ||
      dst_buffer->va;

   const bool track_qcopy_dst =
      dev->host_qcopy_enabled && hk_cmd_track_qcopy_dst_buf(cmd, dst_buffer);
   const bool track_qcopy_src =
      dev->host_qcopy_enabled && hk_cmd_track_qcopy_dst_buf(cmd, src_buffer);
   for (uint32_t r = 0; r < info->regionCount; ++r) {
      const VkBufferCopy2 *region = &info->pRegions[r];
      hk_copy_pending_add(cmd,
                          hk_buffer_address_rw(src_buffer, region->srcOffset),
                          vk_meta_buffer_address(&dev->vk, info->dstBuffer,
                                                 region->dstOffset,
                                                 region->size),
                          region->size, device_address, track_qcopy_dst,
                          track_qcopy_src);
      if (!hoist_ok)
         cmd->copy_pending.hoist_unsafe = true;
   }
   if (dev->host_qcopy_enabled && hk_buf_mark_qcopy_host_write(dev, dst_buffer))
      cmd->copy_pending.qcopy_dst_has_write = true;
   return true;
}

/* Dispatches the copy now. Nothing may be queued (hk_copy_pending_drain()). */
static void
hk_copy_buffer_now(VkCommandBuffer commandBuffer, const VkCopyBufferInfo2 *info)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (dev->g17p_storage_decomp.enabled)
      cmd->g17p_storage.writes_buffer_mem = true;

   if (cmd->state.deferred_clear_count || cmd->state.pending_z_store.cs ||
       cmd->state.pending_dual_store.cs) {
      VK_FROM_HANDLE(hk_buffer, src, info->srcBuffer);
      VK_FROM_HANDLE(hk_buffer, dst, info->dstBuffer);
      for (uint32_t r = 0;
           r < info->regionCount &&
           (cmd->state.deferred_clear_count || cmd->state.pending_z_store.cs ||
            cmd->state.pending_dual_store.cs);
           ++r) {
         const VkBufferCopy2 *region = &info->pRegions[r];
         hk_deferred_clears_hold_buffer_range(cmd, src, region->srcOffset,
                                              region->size, true);
         hk_deferred_clears_hold_buffer_range(cmd, dst, region->dstOffset,
                                              region->size, false);
      }
   }

   VK_FROM_HANDLE(hk_buffer, src_buf, info->srcBuffer);
   VK_FROM_HANDLE(hk_buffer, dst_buf, info->dstBuffer);
   const bool track_dst =
      dev->host_qcopy_enabled && hk_cmd_track_qcopy_dst_buf(cmd, dst_buf);
   const bool track_src =
      dev->host_qcopy_enabled && hk_cmd_track_qcopy_dst_buf(cmd, src_buf);
   const bool mark_dst_write =
      dev->host_qcopy_enabled && hk_buf_mark_qcopy_host_write(dev, dst_buf);
   const struct hk_qcopy_dst_capture qcap =
      hk_qcopy_dst_capture_begin(cmd, track_dst || track_src || mark_dst_write);

   /* Transfer stage: the streams recorded here belong to the transfer
    * class for every recorded dependency. */
   uint64_t lo = UINT64_MAX, hi = 0;
   for (uint32_t r = 0; r < info->regionCount; ++r) {
      lo = MIN2(lo, info->pRegions[r].dstOffset);
      hi = MAX2(hi, info->pRegions[r].dstOffset + info->pRegions[r].size);
   }
   hk_xfer_begin_buffer(cmd, info->dstBuffer, lo, hi);
   cmd->sync.xfer_dst.img_bloom |= hk_buffer_xfer_img_bloom(src_buf);
   const bool was_one_address = cmd->state.xfer_one_address_recording;
   cmd->state.xfer_one_address_recording =
      hk_buffer_has_one_address(src_buf) && hk_buffer_has_one_address(dst_buf);
   hk_xfer_copybuffer2(commandBuffer, info);
   cmd->state.xfer_one_address_recording = was_one_address;
   hk_sync_xfer_end(cmd);
   if (qcap.active) {
      for (uint32_t r = 0; r < info->regionCount; ++r) {
         const VkBufferCopy2 *region = &info->pRegions[r];
         if (track_dst) {
            hk_qcopy_dst_capture_note(
               cmd, &qcap, hk_buffer_address_rw(dst_buf, region->dstOffset),
               region->size, false);
         }
         if (track_src) {
            hk_qcopy_dst_capture_note(
               cmd, &qcap, hk_buffer_address_ro(src_buf, region->srcOffset),
               region->size, false);
         }
      }
      if (mark_dst_write)
         hk_qcopy_dst_capture_mark_write(cmd, &qcap);
   }
   cmd->state.deferred_clear_hold = false;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyBuffer2(VkCommandBuffer commandBuffer, const VkCopyBufferInfo2 *info)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   if (!info->regionCount)
      return;

   if (hk_cmd_buffer_device(cmd)->g17p_storage_decomp.enabled)
      cmd->g17p_storage.writes_buffer_mem = true;

   {
      VK_FROM_HANDLE(hk_buffer, src_buf, info->srcBuffer);
      VK_FROM_HANDLE(hk_buffer, dst_buf, info->dstBuffer);
      hk_cmd_note_alias_fd_buffer(cmd, src_buf);
      if (dst_buf && dst_buf->va_bind_mem) {
         for (uint32_t i = 0; i < info->regionCount; i++)
            hk_cover_note_copy(cmd, src_buf, dst_buf, &info->pRegions[i]);
      }
      hk_cmd_note_alias_fd_buffer(cmd, dst_buf);
   }

   const bool hoist_ok = hk_copy_buffer_can_hoist(cmd, info);
   if (!hoist_ok)
      hk_marker_pending_drain(cmd);
   hk_tiled_upload_pending_drain(cmd);
   hk_as_build_pending_drain(cmd);
   if (hk_copy_buffer_queue(cmd, info, hoist_ok))
      return;
   hk_copy_pending_drain(cmd);
   hk_copy_buffer_now(commandBuffer, info);
}

bool
hk_copy_image_to_buffer_region_size(const struct hk_image *src_image,
                                    const VkBufferImageCopy2 *region,
                                    uint64_t *size_out)
{
   if (!src_image || !region || !size_out)
      return false;

   const struct vk_image *image = &src_image->vk;
   const VkExtent3D extent =
      vk_image_sanitize_extent(image, region->imageExtent);
   const VkFormat aspect_fmt = vk_format_get_aspect_format(
      image->format, region->imageSubresource.aspectMask);
   if (aspect_fmt == VK_FORMAT_UNDEFINED)
      return false;

   const struct util_format_description *fmt =
      vk_format_description(aspect_fmt);
   if (!fmt || !fmt->block.bits || (fmt->block.bits & 7u) != 0 ||
       !fmt->block.width || !fmt->block.height || !fmt->block.depth)
      return false;

   const uint64_t width_bl =
      DIV_ROUND_UP((uint64_t)extent.width, fmt->block.width);
   const uint64_t height_bl =
      DIV_ROUND_UP((uint64_t)extent.height, fmt->block.height);
   const uint64_t depth_bl =
      DIV_ROUND_UP((uint64_t)extent.depth, fmt->block.depth);
   const uint64_t layer_count =
      vk_image_subresource_layer_count(image, &region->imageSubresource);
   const uint64_t slices =
      image->image_type == VK_IMAGE_TYPE_3D ? depth_bl : layer_count;

   if (!width_bl || !height_bl || !slices) {
      *size_out = 0;
      return true;
   }

   const uint64_t row_px =
      region->bufferRowLength ? region->bufferRowLength : extent.width;
   const uint64_t img_h_px =
      region->bufferImageHeight ? region->bufferImageHeight : extent.height;
   const uint64_t row_bl =
      MAX2(DIV_ROUND_UP(row_px, fmt->block.width), width_bl);
   const uint64_t img_h_bl =
      MAX2(DIV_ROUND_UP(img_h_px, fmt->block.height), height_bl);
   const uint64_t el_B = fmt->block.bits / 8u;

   uint64_t row_bytes, row_stride_B, slice_stride_B, last_slice_rows_B,
      last_slice_B, prev_slices_B, total_B;
   if (__builtin_mul_overflow(width_bl, el_B, &row_bytes) ||
       __builtin_mul_overflow(row_bl, el_B, &row_stride_B) ||
       __builtin_mul_overflow(img_h_bl, row_stride_B, &slice_stride_B) ||
       __builtin_mul_overflow(height_bl - 1, row_stride_B,
                              &last_slice_rows_B) ||
       __builtin_add_overflow(last_slice_rows_B, row_bytes, &last_slice_B) ||
       __builtin_mul_overflow(slices - 1, slice_stride_B, &prev_slices_B) ||
       __builtin_add_overflow(prev_slices_B, last_slice_B, &total_B))
      return false;

   *size_out = total_B;
   return true;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyBufferToImage2(VkCommandBuffer commandBuffer,
                         const VkCopyBufferToImageInfo2 *pCopyBufferToImageInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   hk_copy_pending_drain_buffers(cmd);
   hk_as_build_pending_drain(cmd);

   VK_FROM_HANDLE(hk_buffer, src_buf, pCopyBufferToImageInfo->srcBuffer);
   VK_FROM_HANDLE(hk_image, dst_image, pCopyBufferToImageInfo->dstImage);
   hk_cmd_note_alias_fd_buffer(cmd, src_buf);
   hk_cmd_note_alias_fd_image(cmd, dst_image);
   hk_cclear_note_image_non_att_use(cmd, dst_image);
   const struct hk_qcopy_dst_capture qcap = hk_qcopy_dst_capture_begin(
      cmd, dev->host_qcopy_enabled && hk_cmd_track_qcopy_dst_buf(cmd, src_buf));

   /* Transfer stage: the streams recorded here belong to the transfer
    * class for every recorded dependency. */
   const bool sparse_ro_dst = hk_image_is_sparse_ro_only(dst_image);
   const bool prev_sparse_ro_xfer = cmd->state.sparse_ro_xfer_write;
   if (unlikely(sparse_ro_dst))
      cmd->state.sparse_ro_xfer_write = true;
   hk_xfer_begin_image(cmd, pCopyBufferToImageInfo->dstImage);
   cmd->sync.xfer_dst.img_bloom |= hk_buffer_xfer_img_bloom(src_buf);
   hk_xfer_copybuffertoimage2(commandBuffer, pCopyBufferToImageInfo);
   hk_sync_xfer_end(cmd);
   if (unlikely(sparse_ro_dst))
      hk_cmd_finish_sparse_ro_xfer_write(cmd, prev_sparse_ro_xfer);
   if (qcap.active && pCopyBufferToImageInfo->regionCount > 0) {
      for (uint32_t r = 0; r < pCopyBufferToImageInfo->regionCount; ++r) {
         const VkBufferImageCopy2 *region = &pCopyBufferToImageInfo->pRegions[r];
         if (region->bufferOffset >= src_buf->vk.size)
            continue;
         const uint64_t max_size = src_buf->vk.size - region->bufferOffset;
         uint64_t region_size = 0;
         if (!hk_copy_image_to_buffer_region_size(dst_image, region,
                                                  &region_size) ||
             region_size > max_size)
            region_size = max_size;
         if (region_size > 0) {
            hk_qcopy_dst_capture_note(
               cmd, &qcap, hk_buffer_address_ro(src_buf, region->bufferOffset),
               region_size, false);
         }
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyImageToBuffer2(VkCommandBuffer commandBuffer,
                         const VkCopyImageToBufferInfo2 *pCopyImageToBufferInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   hk_copy_pending_drain(cmd);
   if (dev->g17p_storage_decomp.enabled)
      cmd->g17p_storage.writes_buffer_mem = true;

   VK_FROM_HANDLE(hk_buffer, dst_buf, pCopyImageToBufferInfo->dstBuffer);
   VK_FROM_HANDLE(hk_image, src_image, pCopyImageToBufferInfo->srcImage);
   hk_cover_buffer_write(dst_buf, HK_COVER_WRITE_COPY);
   hk_cmd_note_alias_fd_buffer(cmd, dst_buf);
   hk_cmd_note_alias_fd_image(cmd, src_image);
   hk_cclear_note_image_non_att_use(cmd, src_image);
   const bool img2buf_track =
      dev->host_qcopy_enabled && hk_cmd_track_qcopy_dst_buf(cmd, dst_buf);
   const bool img2buf_write =
      dev->host_qcopy_enabled && hk_buf_mark_qcopy_host_write(dev, dst_buf);
   const struct hk_qcopy_dst_capture qcap =
      hk_qcopy_dst_capture_begin(cmd, img2buf_track || img2buf_write);

   /* Transfer stage: the streams recorded here belong to the transfer
    * class for every recorded dependency. */
   hk_xfer_begin_buffer(cmd, pCopyImageToBufferInfo->dstBuffer, 0, UINT64_MAX);
   cmd->sync.xfer_dst.img_bloom |= hk_image_att_bloom_cmd(cmd, &src_image->vk);
   hk_xfer_copyimagetobuffer2(commandBuffer, pCopyImageToBufferInfo);
   hk_sync_xfer_end(cmd);
   if (qcap.active && pCopyImageToBufferInfo->regionCount > 0) {
      if (img2buf_track) {
         for (uint32_t r = 0; r < pCopyImageToBufferInfo->regionCount; ++r) {
            const VkBufferImageCopy2 *region =
               &pCopyImageToBufferInfo->pRegions[r];
            if (region->bufferOffset >= dst_buf->vk.size)
               continue;
            const uint64_t max_size = dst_buf->vk.size - region->bufferOffset;
            uint64_t region_size = 0;
            if (!hk_copy_image_to_buffer_region_size(src_image, region,
                                                     &region_size) ||
                region_size > max_size)
               region_size = max_size;
            if (region_size > 0) {
               hk_qcopy_dst_capture_note(
                  cmd, &qcap, hk_buffer_address_rw(dst_buf, region->bufferOffset),
                  region_size, false);
            }
         }
      }
      if (img2buf_write)
         hk_qcopy_dst_capture_mark_write(cmd, &qcap);
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyImage2(VkCommandBuffer commandBuffer,
                 const VkCopyImageInfo2 *pCopyImageInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);
   VK_FROM_HANDLE(hk_image, src, pCopyImageInfo->srcImage);
   VK_FROM_HANDLE(hk_image, dst, pCopyImageInfo->dstImage);
   hk_cmd_note_alias_fd_image(cmd, src);
   hk_cmd_note_alias_fd_image(cmd, dst);
   hk_cclear_note_image_non_att_use(cmd, src);
   hk_cclear_note_image_non_att_use(cmd, dst);
   hk_zclear_write_image(cmd, dst);
   hk_undef_contents_note_write(cmd, dst);

   if (hk_try_fold_image_copy(cmd, pCopyImageInfo))
      return;

   const bool sparse_ro_dst = hk_image_is_sparse_ro_only(dst);
   const bool prev_sparse_ro_xfer = cmd->state.sparse_ro_xfer_write;
   if (unlikely(sparse_ro_dst))
      cmd->state.sparse_ro_xfer_write = true;

   /* Transfer stage: the streams recorded here belong to the transfer
    * class for every recorded dependency. */
   hk_xfer_begin_image_with_src(cmd, pCopyImageInfo->dstImage, pCopyImageInfo->srcImage);
   hk_xfer_copyimage2(commandBuffer, pCopyImageInfo);
   hk_sync_xfer_end(cmd);
   if (unlikely(sparse_ro_dst))
      hk_cmd_finish_sparse_ro_xfer_write(cmd, prev_sparse_ro_xfer);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdFillBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                 VkDeviceSize dstOffset, VkDeviceSize dstRange, uint32_t data)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);
   if (hk_cmd_buffer_device(cmd)->g17p_storage_decomp.enabled)
      cmd->g17p_storage.writes_buffer_mem = true;

   if (cmd->state.deferred_clear_count || cmd->state.pending_z_store.cs ||
       cmd->state.pending_dual_store.cs) {
      VK_FROM_HANDLE(hk_buffer, buffer, dstBuffer);
      hk_deferred_clears_hold_buffer_range(
         cmd, buffer, dstOffset,
         vk_buffer_range(&buffer->vk, dstOffset, dstRange), false);
   }

   /* Transfer stage: the streams recorded here belong to the transfer
    * class for every recorded dependency. */
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   VK_FROM_HANDLE(hk_buffer, dst_buf, dstBuffer);
   hk_cmd_note_alias_fd_buffer(cmd, dst_buf);
   const uint64_t fill_range = vk_buffer_range(&dst_buf->vk, dstOffset, dstRange);
   hk_cover_note_fill(cmd, dst_buf, dstOffset, fill_range);
   const bool fill_track =
      dev->host_qcopy_enabled && hk_cmd_track_qcopy_dst_buf(cmd, dst_buf);
   const bool fill_write =
      dev->host_qcopy_enabled && hk_buf_mark_qcopy_host_write(dev, dst_buf);
   const struct hk_qcopy_dst_capture qcap =
      hk_qcopy_dst_capture_begin(cmd, fill_track || fill_write);
   hk_xfer_begin_buffer(cmd, dstBuffer, dstOffset, dstOffset + fill_range);
   hk_xfer_fillbuffer(commandBuffer, dstBuffer, dstOffset, dstRange, data);
   hk_sync_xfer_end(cmd);
   if (qcap.active) {
      if (fill_track) {
         hk_qcopy_dst_capture_note(
            cmd, &qcap, hk_buffer_address_rw(dst_buf, dstOffset), fill_range,
            false);
      }
      if (fill_write)
         hk_qcopy_dst_capture_mark_write(cmd, &qcap);
   }
   cmd->state.deferred_clear_hold = false;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdUpdateBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                   VkDeviceSize dstOffset, VkDeviceSize dstRange,
                   const void *pData)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   VK_FROM_HANDLE(hk_buffer, dst_buf, dstBuffer);
   if (dev->g17p_storage_decomp.enabled)
      cmd->g17p_storage.writes_buffer_mem = true;

   hk_cover_note_update(cmd, dst_buf, dstOffset, dstRange, pData);
   hk_cmd_note_alias_fd_buffer(cmd, dst_buf);

   const uint64_t range = vk_buffer_range(&dst_buf->vk, dstOffset, dstRange);
   if (hk_update_buffer_can_hoist(cmd, dst_buf, dstOffset, range)) {
      const uint64_t upload_addr = hk_pool_upload(cmd, pData, range, 16);
      if (!upload_addr) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_POOL_MEMORY);
         return;
      }
      const bool device_address =
         (dst_buf->vk.usage & VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT) ||
         dst_buf->va;
      const bool track_qcopy_dst =
         dev->host_qcopy_enabled && hk_cmd_track_qcopy_dst_buf(cmd, dst_buf);
      hk_copy_pending_add(
         cmd, upload_addr,
         vk_meta_buffer_address(&dev->vk, dstBuffer, dstOffset, range), range,
         device_address, track_qcopy_dst, false);
      if (dev->host_qcopy_enabled &&
          hk_buf_mark_qcopy_host_write(dev, dst_buf))
         cmd->copy_pending.qcopy_dst_has_write = true;
      return;
   }

   hk_copy_pending_drain(cmd);

   if (cmd->state.deferred_clear_count || cmd->state.pending_z_store.cs ||
       cmd->state.pending_dual_store.cs) {
      hk_deferred_clears_hold_buffer_range(cmd, dst_buf, dstOffset, dstRange,
                                           false);
   }

   const bool upd_track =
      dev->host_qcopy_enabled && hk_cmd_track_qcopy_dst_buf(cmd, dst_buf);
   const bool upd_write =
      dev->host_qcopy_enabled && hk_buf_mark_qcopy_host_write(dev, dst_buf);
   const struct hk_qcopy_dst_capture qcap =
      hk_qcopy_dst_capture_begin(cmd, upd_track || upd_write);
   /* Transfer stage: the streams recorded here belong to the transfer
    * class for every recorded dependency. */
   hk_xfer_begin_buffer(cmd, dstBuffer, dstOffset, dstOffset + dstRange);
   hk_xfer_updatebuffer(commandBuffer, dstBuffer, dstOffset, dstRange, pData);
   hk_sync_xfer_end(cmd);
   if (qcap.active) {
      if (upd_track) {
         hk_qcopy_dst_capture_note(
            cmd, &qcap, hk_buffer_address_rw(dst_buf, dstOffset), range, false);
      }
      if (upd_write)
         hk_qcopy_dst_capture_mark_write(cmd, &qcap);
   }
   cmd->state.deferred_clear_hold = false;
}

/* Pending buffer markers (hk_marker_pending).
 *
 * Applications and vkd3d-proton write buffer markers around their passes, to
 * find out later which one hung the GPU. Outside a render pass each marker is
 * compute work, which has a cost beyond its own launch: two passes with a
 * marker between them cannot share a render, and an image clear before the
 * marker has to be a fill instead of the load operation of the next pass.
 *
 * Nothing in Vulkan says that a marker is written at once, only what it waits
 * for and, through later barriers, what waits for it. If no draw or dispatch
 * can read the marker (hk_buffer_transfer_only()), only transfers, the host and
 * other markers can tell when it is written. So such markers are kept until
 *
 *  - a command that is neither a barrier, an image clear nor a render pass,
 *  - a barrier for the host or one that gives a buffer to another queue family,
 *  - a pass that starts a render of its own, unless a marker waits for a clear
 *    that the pass takes as a load operation: then they are written after it,
 *  - the end of the command buffer,
 *
 * and are then written in the order they were recorded.
 *
 * A dependency chain can lead through a marker: from what it waits for to what
 * a later barrier makes wait for transfers. hk_marker_pending_barrier() links
 * the two directly. When the markers are written, they get the barriers that
 * were recorded in the meantime (hk_marker_pending_write()). */

/* Whether only transfers and the host can access a range of a buffer: its usage
 * allows nothing else, and no other buffer or image shares the memory. */
static bool
hk_buffer_transfer_only(struct hk_device *dev, const struct hk_buffer *buffer,
                        uint64_t offset, uint64_t size)
{
   const VkBufferUsageFlags2 transfer =
      VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT;

   /* hk_sync_note_buffer_va_bind() doesn't track sparse buffers, imported or
    * exportable memory. */
   if (!buffer || !buffer->va_bind_tracked || !buffer->va_bind_mem ||
       buffer->vk.create_flags || (buffer->vk.usage & ~transfer) ||
       offset > buffer->vk.size || size > buffer->vk.size - offset)
      return false;

   struct hk_device_memory *mem = buffer->va_bind_mem;
   const uint64_t lo = buffer->va_bind_lo + offset;
   const uint64_t hi = lo + size;
   const struct uinterval units = hk_va_bind_units(lo, hi);

   simple_mtx_lock(&dev->image_va_binds_lock);
   bool shared = mem->image_va_binds_all_aliased;
   if (!shared) {
      uinterval_tree_foreach(struct hk_buffer, other, units,
                             &mem->buffer_va_binds, va_bind_node) {
         shared |=
            other != buffer && other->va_bind_lo < hi && lo < other->va_bind_hi;
      }
      uinterval_tree_foreach(struct hk_image, other, units,
                             &mem->image_va_binds, va_bind_node) {
         shared |= other->va_bind_lo < hi && lo < other->va_bind_hi;
      }
   }
   simple_mtx_unlock(&dev->image_va_binds_lock);
   return !shared;
}

static void
hk_append_marker(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                 const struct hk_buffer *buffer, uint64_t offset,
                 uint32_t value)
{
   struct hk_device *wdev = hk_cmd_buffer_device(cmd);
   const uint64_t addr = hk_buffer_address_rw(buffer, offset);

   hk_append_imm_write_dedup(cs, addr, value, true);
   if (unlikely(hk_buffer_sparse_unmapped_dst(wdev, buffer)))
      cs->imm_writes_sparse_dst = true;
   if (wdev->host_qcopy_enabled) {
      if (hk_cmd_track_qcopy_dst_buf(cmd, buffer))
         hk_cs_note_qcopy_dst_write(cs, addr, sizeof(uint32_t));
      if (hk_buf_mark_qcopy_host_write(wdev, buffer))
         cs->qcopy_dst_has_write = true;
   }
}

/* Outside a render pass */
static void
hk_write_marker(struct hk_cmd_buffer *cmd, struct hk_buffer *buffer,
                uint64_t offset, uint32_t value, uint16_t src_kinds)
{
   hk_xfer_begin_buffer(cmd, hk_buffer_to_handle(buffer), offset,
                        offset + sizeof(uint32_t));
   const bool saved_imm = cmd->state.imm_write_recording;
   cmd->state.imm_write_recording = true;
   struct hk_cs *cs = hk_sync_get_marker_cs(cmd, src_kinds);
   cmd->state.imm_write_recording = saved_imm;
   if (cs)
      hk_append_marker(cmd, cs, buffer, offset, value);
   hk_sync_xfer_end(cmd);
}

/* Inside an active render pass: coalesce into post_gfx without splitting
 * the render pass or blocking suspend/resume. Record transfer history
 * and any requested non-render source dependencies on post_gfx.
 *
 * If post_gfx already exists from before a lazily-created render stream
 * (for example, a marker before the first draw of a resumed pass or
 * after a mid-pass split) and this marker's source scope reaches a
 * stream newer than post_gfx, close the earlier post_gfx first so the
 * new marker stream follows both the newer source and the earlier
 * marker batch in list order without creating a forward dependency. */
static void
hk_write_marker_in_pass(struct hk_cmd_buffer *cmd, struct hk_buffer *buffer,
                        uint64_t offset, uint32_t value, uint16_t src_kinds)
{
   if (cmd->current_cs.post_gfx &&
       hk_sync_post_gfx_precedes_src(cmd, cmd->current_cs.post_gfx,
                                     src_kinds | HK_SYNC_XFER))
      hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.post_gfx);
   hk_xfer_begin_buffer(cmd, hk_buffer_to_handle(buffer), offset,
                        offset + sizeof(uint32_t));
   struct hk_cs *cs =
      hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.post_gfx, true);
   if (cs) {
      hk_sync_note_marker_stream(cmd, cs, src_kinds);
      cmd->sync.in_pass_marker_cs = cs;
      hk_append_marker(cmd, cs, buffer, offset, value);
   }
   hk_sync_xfer_end(cmd);
}

/* A dependency that the application did not record itself */
static void
hk_marker_barrier(struct hk_cmd_buffer *cmd, VkPipelineStageFlags2 src_stages,
                  VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stages,
                  VkAccessFlags2 dst_access)
{
   const VkMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src_stages,
      .srcAccessMask = src_access,
      .dstStageMask = dst_stages,
      .dstAccessMask = dst_access,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &barrier,
   };
   const bool was_driver_barrier = cmd->driver_barrier;
   cmd->driver_barrier = true;
   hk_CmdPipelineBarrier2(vk_command_buffer_to_handle(&cmd->vk), &dep);
   cmd->driver_barrier = was_driver_barrier;
}

/* Take the pending markers, and what they wait for. The stream that holds them
 * is the one that follows the barriers before the first marker. The barriers
 * after it belong to the next stream: add m->anatomy_bar when they are written.
 */
static uint16_t
hk_marker_pending_take(struct hk_cmd_buffer *cmd, struct hk_marker_pending *m)
{
   *m = cmd->marker_pending;
   memset(&cmd->marker_pending, 0, sizeof(cmd->marker_pending));
   SWAP(cmd->anatomy_bar, m->anatomy_bar);

   /* A pass may have taken the clear, so that is graphics work now. */
   return hk_sync_kinds_src(m->src_stages) |
          (m->after_clear ? HK_SYNC_GFX | HK_SYNC_XFER : 0);
}

static void
hk_marker_pending_write(struct hk_cmd_buffer *cmd, bool before_render)
{
   if (!cmd->marker_pending.count)
      return;

   struct hk_marker_pending m;
   const uint16_t src_kinds = hk_marker_pending_take(cmd, &m);

   perf_debug(cmd, "Buffer markers: %u together", m.count);
   if (m.count > 1) {
      hk_frame_anatomy_note(hk_cmd_buffer_device(cmd),
                            "buffer markers: %u together", m.count);
   }

   if (m.after_clear && cmd->state.deferred_clear_count)
      hk_flush_deferred_clears(cmd);

   /* Markers write no image, so what layout transitions discarded since they
    * were recorded stays discarded. */
   const uint32_t undef_count = cmd->undef_contents.count;

   for (uint32_t i = 0; i < m.count; ++i) {
      const struct hk_marker_write *w = &m.writes[i];
      /* Clears and pending depth/stencil stores after the markers can stay
       * live when the marker writes disjoint memory. */
      if (cmd->state.deferred_clear_count || cmd->state.pending_z_store.cs ||
          cmd->state.pending_dual_store.cs) {
         hk_deferred_clears_hold_buffer_range(cmd, w->buffer, w->offset,
                                              sizeof(uint32_t), false);
      }
      hk_write_marker(cmd, w->buffer, w->offset, w->value, src_kinds);
      cmd->state.deferred_clear_hold = false;
   }
   /* End their stream. If it stayed open, a barrier after the render would add
    * the queued writes to it, and the next pass could not continue the render
    * (hk_m5_pass_merge_begin_ex()). */
   if (before_render)
      hk_cmd_buffer_end_compute(cmd);
   hk_anatomy_bar_add(&cmd->anatomy_bar, &m.anatomy_bar);

   /* The barriers that were recorded before the markers were written. The next
    * render doesn't have to wait for markers that it can't read, only for what
    * they wait for, and hk_marker_pending_barrier() took care of that. */
   if (!before_render && m.dst_stages) {
      hk_marker_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                        VK_ACCESS_2_TRANSFER_WRITE_BIT, m.dst_stages,
                        m.dst_access);
   } else if (hk_sync_kinds_dst(m.dst_stages) & HK_SYNC_XFER) {
      hk_marker_barrier(
         cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
         VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
         VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
   }
   cmd->undef_contents.count = undef_count;
}

void
hk_marker_pending_flush(struct hk_cmd_buffer *cmd)
{
   hk_marker_pending_write(cmd, false);
}

/* Whether compute work can be recorded between the application's commands. */
static bool
hk_marker_pending_can_write(const struct hk_cmd_buffer *cmd)
{
   return !cmd->sync.in_pass && !cmd->current_cs.gfx && !cmd->in_meta &&
          !cmd->sync.xfer_depth && !cmd->sync.kind_override &&
          !cmd->state.deferred_clear_flushing;
}

void
hk_marker_pending_drain_slow(struct hk_cmd_buffer *cmd)
{
   if (hk_marker_pending_can_write(cmd))
      hk_marker_pending_write(cmd, false);
}

static void
hk_marker_pending_note_barrier(struct hk_marker_pending *m,
                               VkPipelineStageFlags2 src_stages,
                               VkPipelineStageFlags2 dst_stages,
                               VkAccessFlags2 dst_access,
                               VkPipelineStageFlags2 *chain)
{
   const uint16_t src_kinds = hk_sync_kinds_src(src_stages);
   if (!(src_kinds & HK_SYNC_XFER))
      return;

   m->dst_stages |= dst_stages;
   m->dst_access |= dst_access;
   if (src_kinds != HK_SYNC_ALL && (m->src_stages & ~src_stages))
      *chain |= dst_stages;
}

/* A barrier while markers are pending, before it is recorded. */
void
hk_marker_pending_barrier(struct hk_cmd_buffer *cmd,
                          const VkDependencyInfo *dep)
{
   struct hk_marker_pending *m = &cmd->marker_pending;

   bool write = dep->pNext || hk_sync_dependency_has_host_access(dep);
   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; ++i) {
      write |= dep->pBufferMemoryBarriers[i].srcQueueFamilyIndex !=
               dep->pBufferMemoryBarriers[i].dstQueueFamilyIndex;
   }
   if (write)
      hk_marker_pending_drain(cmd);
   if (!m->count)
      return;

   VkPipelineStageFlags2 chain = 0;
   for (uint32_t i = 0; i < dep->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &dep->pMemoryBarriers[i];
      hk_marker_pending_note_barrier(m, b->srcStageMask, b->dstStageMask,
                                     b->dstAccessMask, &chain);
   }
   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &dep->pBufferMemoryBarriers[i];
      hk_marker_pending_note_barrier(m, b->srcStageMask, b->dstStageMask,
                                     b->dstAccessMask, &chain);
   }
   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &dep->pImageMemoryBarriers[i];
      hk_marker_pending_note_barrier(m, b->srcStageMask, b->dstStageMask,
                                     b->dstAccessMask, &chain);
   }

   /* Its first scope holds all the stages the markers wait for, so this ends
    * here when it comes back for the new barrier. */
   if (chain)
      hk_marker_barrier(cmd, m->src_stages, 0, chain, 0);
}

/* A render pass begins. */
void
hk_marker_pending_before_pass(struct hk_cmd_buffer *cmd,
                              const VkRenderingInfo *info)
{
   struct hk_marker_pending *m = &cmd->marker_pending;

   m->before_render = false;
   if (!hk_marker_pending_can_write(cmd))
      return;

   /* No work may come between a suspended pass and the one that resumes it. */
   if (info->flags &
       (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)) {
      hk_marker_pending_write(cmd, false);
      return;
   }

   /* The pass may continue the last render, or take the clear that a marker
    * waits for (hk_take_deferred_clears_ex()). If it does neither, the markers
    * are written before it (hk_marker_pending_new_render()). */
   m->before_render = true;
}

/* The render pass starts a render of its own. */
void
hk_marker_pending_new_render(struct hk_cmd_buffer *cmd)
{
   if (cmd->marker_pending.before_render && hk_marker_pending_can_write(cmd))
      hk_marker_pending_write(cmd, true);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdWriteBufferMarker2AMD(VkCommandBuffer commandBuffer,
                            VkPipelineStageFlags2 stage, VkBuffer dstBuffer,
                            VkDeviceSize dstOffset, uint32_t marker)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   cmd->state.reorder_fence_epoch++;
   hk_fs2cs_flush_pending(cmd);
   hk_copy_pending_drain_keep_markers(cmd);
   if (hk_cmd_buffer_device(cmd)->g17p_storage_decomp.enabled)
      cmd->g17p_storage.writes_buffer_mem = true;
   VK_FROM_HANDLE(hk_buffer, buffer, dstBuffer);
   hk_cover_buffer_write_range(buffer, dstOffset, sizeof(uint32_t),
                               HK_COVER_WRITE_MARKER);
   hk_cmd_note_alias_fd_buffer(cmd, buffer);

   const uint16_t src_kinds = hk_sync_kinds_src(stage);
   const bool after_clear = cmd->state.deferred_clear_count &&
                            (src_kinds & (HK_SYNC_GFX | HK_SYNC_XFER));

   if (hk_marker_pending_can_write(cmd)) {
      struct hk_marker_pending *m = &cmd->marker_pending;
      if (hk_buffer_transfer_only(hk_cmd_buffer_device(cmd), buffer, dstOffset,
                                  sizeof(uint32_t))) {
         if (m->count == HK_MARKER_PENDING_MAX)
            hk_marker_pending_flush(cmd);
         if (!m->count)
            SWAP(cmd->anatomy_bar, m->anatomy_bar);
         m->after_clear |= after_clear && cmd->state.deferred_clear_count != 0;
         /* As a first scope, TOP_OF_PIPE is NONE. */
         m->src_stages |= stage & ~VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
         m->writes[m->count++] = (struct hk_marker_write){
            .buffer = buffer,
            .offset = dstOffset,
            .value = marker,
         };
         return;
      }

      /* Markers are written in the order they were recorded. */
      hk_marker_pending_drain(cmd);
   }

   if (cmd->state.deferred_clear_count) {
      if (src_kinds & (HK_SYNC_GFX | HK_SYNC_XFER))
         hk_flush_deferred_clears(cmd);
      else
         hk_deferred_clears_hold_buffer_range(cmd, buffer, dstOffset,
                                              sizeof(uint32_t), false);
   } else if ((cmd->state.pending_z_store.cs ||
               cmd->state.pending_dual_store.cs) &&
              !cmd->sync.in_pass && !cmd->current_cs.gfx) {
      hk_deferred_clears_hold_buffer_range(cmd, buffer, dstOffset,
                                           sizeof(uint32_t), false);
   }

   if (cmd->sync.in_pass || cmd->current_cs.gfx) {
      if (unlikely(cmd->used_gfx && cmd->state.gfx.render.deferred_color_mask))
         hk_m5_materialize_deferred_colors(cmd, NULL);

      if (unlikely(cmd->marker_pending.count)) {
         struct hk_marker_pending m;
         const uint16_t pending_kinds = hk_marker_pending_take(cmd, &m);
         for (uint32_t i = 0; i < m.count; ++i) {
            hk_write_marker_in_pass(cmd, m.writes[i].buffer, m.writes[i].offset,
                                    m.writes[i].value, pending_kinds);
         }
         hk_anatomy_bar_add(&cmd->anatomy_bar, &m.anatomy_bar);
         /* No barrier can be recorded here. Only transfers can tell. */
         if (m.dst_stages && cmd->current_cs.post_gfx)
            hk_sync_after_stream(cmd, cmd->current_cs.post_gfx, HK_SYNC_XFER);
      }
      hk_write_marker_in_pass(cmd, buffer, dstOffset, marker, src_kinds);
   } else {
      hk_write_marker(cmd, buffer, dstOffset, marker, src_kinds);
   }
   cmd->state.deferred_clear_hold = false;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdWriteMarkerToMemoryAMD(VkCommandBuffer commandBuffer,
                             const VkMemoryMarkerInfoAMD *pInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   uint64_t offset_B;
   VkBuffer dst = hk_address_range_buffer(cmd, pInfo->dstRange.address,
                                          sizeof(uint32_t), pInfo->dstFlags,
                                          &offset_B, true);
   if (dst != VK_NULL_HANDLE)
      hk_CmdWriteBufferMarker2AMD(commandBuffer, pInfo->stage, dst, offset_B,
                                  pInfo->marker);
}

VkBuffer
hk_address_range_buffer(struct hk_cmd_buffer *cmd, uint64_t address,
                        uint64_t size_B, VkAddressCommandFlagsKHR flags,
                        uint64_t *offset_B, bool writes)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   *offset_B = 0;
   const struct hk_buffer *sparse =
      hk_address_command_buffer(dev, address, flags, offset_B);
   if (sparse)
      return hk_buffer_to_handle((struct hk_buffer *)sparse);

   const VkBufferUsageFlags2 usage =
      VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT |
      VK_BUFFER_USAGE_2_UNIFORM_TEXEL_BUFFER_BIT |
      VK_BUFFER_USAGE_2_STORAGE_TEXEL_BUFFER_BIT |
      VK_BUFFER_USAGE_2_UNIFORM_BUFFER_BIT |
      VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT |
      VK_BUFFER_USAGE_2_INDIRECT_BUFFER_BIT |
      VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT;
   const VkBufferUsageFlags2CreateInfo usage_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO,
      .usage = usage,
   };
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .pNext = &usage_info,
      .size = MAX2(size_B, 1),
      .usage = (VkBufferUsageFlags)usage,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };

   VkBuffer handle;
   VkResult result =
      vk_meta_create_buffer(&cmd->vk, &dev->meta, &info, &handle);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return VK_NULL_HANDLE;
   }

   VK_FROM_HANDLE(hk_buffer, buffer, handle);
   buffer->vk.device_address = address;
   if (writes) {
      hk_cover_address_write_ex(dev, address, size_B, size_B == 0, false,
                                HK_COVER_PHYS_COPY_MEM);
   }
   buffer->raw_addr_wrapper = true;
   return handle;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyMemoryKHR(VkCommandBuffer commandBuffer,
                    const VkCopyDeviceMemoryInfoKHR *pCopyMemoryInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   /* Raw address ranges are never queued: nothing says which buffer's bytes
    * an address reaches, so the queue could not tell two of them apart. */
   hk_copy_pending_drain(cmd);

   for (uint32_t r = 0; r < pCopyMemoryInfo->regionCount; ++r) {
      const VkDeviceMemoryCopyKHR *region = &pCopyMemoryInfo->pRegions[r];
      const uint64_t size_B = region->srcRange.size;
      if (!size_B)
         continue;

      uint64_t src_off, dst_off;
      VkBuffer src = hk_address_range_buffer(
         cmd, region->srcRange.address, size_B, region->srcFlags, &src_off,
         false);
      VkBuffer dst = hk_address_range_buffer(
         cmd, region->dstRange.address, size_B, region->dstFlags, &dst_off,
         true);
      if (src == VK_NULL_HANDLE || dst == VK_NULL_HANDLE)
         return;

      const VkBufferCopy2 copy = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
         .srcOffset = src_off,
         .dstOffset = dst_off,
         .size = size_B,
      };
      const VkCopyBufferInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
         .srcBuffer = src,
         .dstBuffer = dst,
         .regionCount = 1,
         .pRegions = &copy,
      };
      hk_copy_buffer_now(commandBuffer, &info);
   }
}

static bool
hk_memory_image_region(struct hk_cmd_buffer *cmd,
                       const VkDeviceMemoryImageCopyKHR *region, bool writes,
                       VkBuffer *buffer, VkBufferImageCopy2 *copy)
{
   uint64_t offset_B;
   *buffer = hk_address_range_buffer(cmd, region->addressRange.address,
                                     region->addressRange.size,
                                     region->addressFlags, &offset_B, writes);
   *copy = (VkBufferImageCopy2){
      .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
      .bufferOffset = offset_B,
      .bufferRowLength = region->addressRowLength,
      .bufferImageHeight = region->addressImageHeight,
      .imageSubresource = region->imageSubresource,
      .imageOffset = region->imageOffset,
      .imageExtent = region->imageExtent,
   };
   return *buffer != VK_NULL_HANDLE;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyMemoryToImageKHR(VkCommandBuffer commandBuffer,
                           const VkCopyDeviceMemoryImageInfoKHR *pCopyMemoryInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);

   for (uint32_t r = 0; r < pCopyMemoryInfo->regionCount; ++r) {
      const VkDeviceMemoryImageCopyKHR *region = &pCopyMemoryInfo->pRegions[r];
      VkBuffer src;
      VkBufferImageCopy2 copy;
      if (!hk_memory_image_region(cmd, region, false, &src, &copy))
         return;

      const VkCopyBufferToImageInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
         .srcBuffer = src,
         .dstImage = pCopyMemoryInfo->image,
         .dstImageLayout = region->imageLayout,
         .regionCount = 1,
         .pRegions = &copy,
      };
      hk_CmdCopyBufferToImage2(commandBuffer, &info);
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyImageToMemoryKHR(VkCommandBuffer commandBuffer,
                           const VkCopyDeviceMemoryImageInfoKHR *pCopyMemoryInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);

   for (uint32_t r = 0; r < pCopyMemoryInfo->regionCount; ++r) {
      const VkDeviceMemoryImageCopyKHR *region = &pCopyMemoryInfo->pRegions[r];
      VkBuffer dst;
      VkBufferImageCopy2 copy;
      if (!hk_memory_image_region(cmd, region, true, &dst, &copy))
         return;

      const VkCopyImageToBufferInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
         .srcImage = pCopyMemoryInfo->image,
         .srcImageLayout = region->imageLayout,
         .dstBuffer = dst,
         .regionCount = 1,
         .pRegions = &copy,
      };
      hk_CmdCopyImageToBuffer2(commandBuffer, &info);
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdFillMemoryKHR(VkCommandBuffer commandBuffer,
                    const VkDeviceAddressRangeKHR *pDstRange,
                    VkAddressCommandFlagsKHR dstFlags, uint32_t data)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);

   if (!pDstRange->size)
      return;

   uint64_t offset_B;
   VkBuffer dst = hk_address_range_buffer(cmd, pDstRange->address,
                                          pDstRange->size, dstFlags, &offset_B,
                                          true);
   if (dst != VK_NULL_HANDLE)
      hk_CmdFillBuffer(commandBuffer, dst, offset_B, pDstRange->size, data);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdUpdateMemoryKHR(VkCommandBuffer commandBuffer,
                      const VkDeviceAddressRangeKHR *pDstRange,
                      VkAddressCommandFlagsKHR dstFlags, VkDeviceSize dataSize,
                      const void *pData)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);

   if (!dataSize)
      return;

   uint64_t offset_B;
   VkBuffer dst = hk_address_range_buffer(cmd, pDstRange->address,
                                          MAX2(pDstRange->size, dataSize),
                                          dstFlags, &offset_B, true);
   if (dst != VK_NULL_HANDLE)
      hk_CmdUpdateBuffer(commandBuffer, dst, offset_B, dataSize, pData);
}
