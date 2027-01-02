/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_render_pack.h"

#include <stdlib.h>
#include <string.h>

#include "aurora/genxml/agx3_cmdstream.h"
#include "aurora/lib/agx3c_va.h"
#include "aurora/lib/agx_vdm_stream_link_core.h"
#include "aurora/lib/agx_vdm_stream_terminate_core.h"
#include "util/bitscan.h"
#include "util/macros.h"
#include "util/set.h"
#include "util/u_atomic.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_image.h"

static_assert(HK_RENDER_PACK_COLORS == HK_MAX_RTS,
              "one render pack slot per colour attachment");
static_assert(AGX_VDM_STREAM_TERMINATE_CORE_LENGTH <=
                 AGX_VDM_STREAM_LINK_CORE_LENGTH,
              "a stream link covers the terminate record it replaces");

const char *
hk_render_pack_continues(const struct hk_render_pack_pass *a,
                         const struct hk_render_pack_pass *b, bool ordered,
                         bool non_local_src, bool att_visible)
{
   if (!a || !b)
      return "null";

   const bool a_susp = (a->flags & VK_RENDERING_SUSPENDING_BIT) != 0;
   const bool b_res = (b->flags & VK_RENDERING_RESUMING_BIT) != 0;
   const bool b_susp = (b->flags & VK_RENDERING_SUSPENDING_BIT) != 0;
   if (a_susp != b_res)
      return "flags";
   if (memcmp(&a->area, &b->area, sizeof(a->area)) ||
       a->layer_count != b->layer_count || a->view_mask != b->view_mask ||
       a->color_count != b->color_count ||
       a->color_count > HK_RENDER_PACK_COLORS)
      return "geometry";
   /* The in-buffer continuation keeps multiview passes apart too
    * (hk_m5_pass_merge_refusal()). */
   if (a->view_mask)
      return "multiview";

   unsigned attachments = 0;
   for (unsigned i = 0; i < HK_RENDER_PACK_SLOTS; ++i) {
      if (i >= a->color_count && i < HK_RENDER_PACK_COLORS)
         continue;

      const struct hk_render_pack_att *x = &a->att[i];
      const struct hk_render_pack_att *y = &b->att[i];
      if ((x->iview != NULL) != (y->iview != NULL))
         return "presence";
      if (!x->iview)
         continue;

      attachments++;
      if (x->iview != y->iview)
         return "view";
      if (x->samples != y->samples)
         return "sample count";
      /* B continues what A left in the tiles: it must load it (a resuming
       * instance always continues A's tiles regardless of loadOp), and either
       * keep A's store op, discard a stored attachment (STORE -> DONT_CARE
       * without resolve) when B is not suspending, or keep A's depth/stencil
       * store across a read-only continuation (STORE -> NONE without resolve).
       * A must not have resolved; B may terminate the merged pass with a
       * colour resolve across a framebuffer-local dependency. */
      if (!b_res && y->load_op != VK_ATTACHMENT_LOAD_OP_LOAD)
         return "load op";
      const bool is_color = i < a->color_count;
      const bool store_drop =
         is_color && !b_susp &&
         x->store_op == VK_ATTACHMENT_STORE_OP_STORE &&
         y->store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE;
      /* A non-suspending depth/stencil continuation without resolve may either
       * discard A's store at the end of the merged pass (STORE -> DONT_CARE) or
       * keep A's store across a read-only continuation (STORE -> NONE). */
      const bool zs_store_drop =
         !is_color && !b_susp &&
         x->store_op == VK_ATTACHMENT_STORE_OP_STORE &&
         y->store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE &&
         y->resolve_mode == VK_RESOLVE_MODE_NONE;
      const bool zs_store_keep =
         !is_color && !b_susp &&
         x->store_op == VK_ATTACHMENT_STORE_OP_STORE &&
         y->store_op == VK_ATTACHMENT_STORE_OP_NONE &&
         y->resolve_mode == VK_RESOLVE_MODE_NONE;
      if (is_color && x->g17p_storage_decomp && !x->g17p_uncompressed_eot &&
          (a_susp || b_res || b_susp))
         return "g17p storage suspend/resume";
      if (is_color && x->g17p_storage_decomp && !x->g17p_uncompressed_eot &&
          x->store_op == VK_ATTACHMENT_STORE_OP_STORE) {
         if (store_drop)
            return "g17p storage store drop";
         if (y->g17p_uncompressed_eot)
            return "g17p storage uncompressed eot";
      }
      if (is_color && x->g17p_storage_decomp &&
          x->g17p_uncompressed_eot != y->g17p_uncompressed_eot)
         return "g17p storage eot mismatch";
      if (y->store_op != x->store_op && !store_drop && !zs_store_drop &&
          !zs_store_keep)
         return "store op";
      if (x->resolve_mode != VK_RESOLVE_MODE_NONE)
         return "resolve";
      const bool y_resolves = y->resolve_mode != VK_RESOLVE_MODE_NONE;
      if (y_resolves && (!is_color || ordered || non_local_src || b_susp))
         return "resolve";
      const uint32_t y_flags =
         y_resolves
            ? (y->flags &
               ~VK_RENDERING_ATTACHMENT_RESOLVE_SKIP_TRANSFER_FUNCTION_BIT_KHR)
            : y->flags;
      if (x->flags != y_flags)
         return "flags";
      /* The same layout in both: a layout transition between them that
       * recorded no work left the memory as A stored it
       * (hk_render_pack_classify()). */
      if (x->layout != y->layout)
         return "layout";
      /* Nothing in B may read the attachment's memory, which A's store would
       * have written and the merged pass writes only at its end. Feedback
       * loops and aliases are the ways it could without a descriptor, but for
       * input attachments (hk_render_pack_boundary()). An
       * alias needs a dependency that makes A's attachment writes visible to
       * B's shaders, which only an ordered one does: after a
       * framebuffer-local one, a read through an alias races with A's
       * writes whether or not the instances pack. The in-buffer continuation
       * draws the same line (hk_m5_ordered_attachment_refusal()). */
      if (x->layout == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT ||
          y->layout == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT)
         return "feedback loop layout";
      if ((x->flags | y->flags) &
          VK_RENDERING_ATTACHMENT_INPUT_ATTACHMENT_FEEDBACK_BIT_KHR)
         return "input attachment feedback";
      if (x->feedback_loop || y->feedback_loop)
         return "feedback loop";
      if (ordered && att_visible && (x->aliasable || y->aliasable))
         return "ordered with an aliasable image";
   }
   if (!attachments)
      return "no attachments";

   /* An ordered dependency that makes A's attachment writes visible to B's
    * shaders requires attachment-only layouts so no descriptor can read A's
    * unstored attachments. Within one command buffer the continuation may
    * instead show that no descriptor set is bound, which another command
    * buffer's recording cannot. */
   if (ordered && att_visible && !b->layout_proof)
      return "ordered without attachment-only layouts";
   return NULL;
}

/* The resources two tile programs take. The programs themselves are named
 * by address, and on M5 every command buffer records its own copies
 * (hk_cmd_reserve_ioto_program()), so equal programs of two command buffers
 * have different addresses; hk_render_pack_streams_match() proves them the
 * same programs from what built them instead. */
static bool
bg_eot_resources_equal(const struct hk_bg_eot *a, const struct hk_bg_eot *b)
{
   return a->primary_storage_B == b->primary_storage_B &&
          a->staging_storage_B == b->staging_storage_B &&
          a->rsrc_spec == b->rsrc_spec;
}

static struct agx_zls_control_packed
effective_zls_control(const struct hk_cs *cs)
{
   if (!cs->render_pack_zls_elided_aspects)
      return cs->cr.zls_control;

   agx_unpack(NULL, &cs->cr.zls_control, ZLS_CONTROL, cur);
   agx_unpack(NULL, &cs->render_pack_full_zls_control, ZLS_CONTROL, full);
   if (cs->render_pack_zls_elided_aspects & VK_IMAGE_ASPECT_DEPTH_BIT) {
      cur.z_load = full.z_load;
      cur.z_store = full.z_store;
      cur.z_load_compress = full.z_load_compress;
      cur.z_store_compress = full.z_store_compress;
      cur.z_load_tiling = full.z_load_tiling;
      cur.z_store_tiling = full.z_store_tiling;
      cur.z_format = full.z_format;
      cur.z_resolve = full.z_resolve;
   }
   if (cs->render_pack_zls_elided_aspects & VK_IMAGE_ASPECT_STENCIL_BIT) {
      cur.s_load = full.s_load;
      cur.s_store = full.s_store;
      cur.s_load_compress = full.s_load_compress;
      cur.s_store_compress = full.s_store_compress;
      cur.s_load_tiling = full.s_load_tiling;
      cur.s_store_tiling = full.s_store_tiling;
      cur.s_resolve = full.s_resolve;
   }
   struct agx_zls_control_packed out;
   agx_pack(&out, ZLS_CONTROL, cfg) {
      cfg = cur;
   }
   return out;
}

static const struct hk_render_depth_state *
effective_depth(const struct hk_cs *cs)
{
   return (cs->render_pack_zls_elided_aspects & VK_IMAGE_ASPECT_DEPTH_BIT)
             ? &cs->render_pack_full_depth
             : &cs->cr.depth;
}

static const struct hk_render_stencil_state *
effective_stencil(const struct hk_cs *cs)
{
   return (cs->render_pack_zls_elided_aspects & VK_IMAGE_ASPECT_STENCIL_BIT)
             ? &cs->render_pack_full_stencil
             : &cs->cr.stencil;
}

/* Whether the background object's depth and stencil (the attachments' clear
 * values) never reach `cs`'s tiles when it continues an earlier member: every
 * depth or stencil buffer it has is loaded instead, or its load was dropped
 * (render_pack_zls_elided_load), and the tiles hold what that member left.
 * vkd3d-proton passes a clear value with every attachment, loaded or not, so
 * two command buffers continuing one pass may carry different ones. */
static bool
background_object_unused(const struct hk_cs *cs)
{
   const struct agx_zls_control_packed zls_packed = effective_zls_control(cs);
   agx_unpack(NULL, &zls_packed, ZLS_CONTROL, zls);
   return (!effective_depth(cs)->buffer || zls.z_load ||
           (cs->render_pack_zls_elided_load & VK_IMAGE_ASPECT_DEPTH_BIT)) &&
          (!effective_stencil(cs)->buffer || zls.s_load ||
           (cs->render_pack_zls_elided_load & VK_IMAGE_ASPECT_STENCIL_BIT));
}

static void
hk_render_pack_zs_store_masks(const struct hk_render_pack_pass *pass,
                              uint8_t *keep_mask, uint8_t *drop_mask)
{
   uint8_t keep = 0, drop = 0;
   if (pass && !(pass->flags & VK_RENDERING_SUSPENDING_BIT)) {
      const struct hk_render_pack_att *yd = &pass->att[HK_RENDER_PACK_DEPTH];
      const struct hk_render_pack_att *ys = &pass->att[HK_RENDER_PACK_STENCIL];
      if (yd->iview && yd->resolve_mode == VK_RESOLVE_MODE_NONE) {
         if (yd->store_op == VK_ATTACHMENT_STORE_OP_NONE)
            keep |= VK_IMAGE_ASPECT_DEPTH_BIT;
         else if (yd->store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE)
            drop |= VK_IMAGE_ASPECT_DEPTH_BIT;
      }
      if (ys->iview && ys->resolve_mode == VK_RESOLVE_MODE_NONE) {
         if (ys->store_op == VK_ATTACHMENT_STORE_OP_NONE)
            keep |= VK_IMAGE_ASPECT_STENCIL_BIT;
         else if (ys->store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE)
            drop |= VK_IMAGE_ASPECT_STENCIL_BIT;
      }
   }
   if (keep_mask)
      *keep_mask = keep;
   if (drop_mask)
      *drop_mask = drop;
}

/* Whether `b`'s ZLS control is compatible with continuing `a`'s: `a` may clear
 * depth/stencil (z_load/s_load == 0) while `b` loads what `a` left in the
 * tiles, either stream may have elided an untouched depth/stencil plane whose
 * full descriptor was saved before hk_g17p_zls_elide(), either stream may have
 * dropped a dead z_store/s_store that hk_render_pack_add() unions back, and a
 * non-suspending continuation without resolve in `zs_store_diff_mask` may
 * either keep `a`'s store (STORE -> NONE) or discard it at the end of the
 * merged pass (STORE -> DONT_CARE). Every other ZLS bit (formats, tiling,
 * compression, resolve) must match. */
static bool
zls_control_compatible(const struct hk_cs *a, const struct hk_cs *b,
                       uint8_t zs_store_diff_mask)
{
   const struct agx_zls_control_packed ctrl_a = effective_zls_control(a);
   const struct agx_zls_control_packed ctrl_b = effective_zls_control(b);

   if (!memcmp(&ctrl_a, &ctrl_b, sizeof(ctrl_a)))
      return true;

   agx_unpack(NULL, &ctrl_a, ZLS_CONTROL, za);
   agx_unpack(NULL, &ctrl_b, ZLS_CONTROL, zb);
   if (za.z_load && !zb.z_load) {
      if (!(b->render_pack_zls_elided_load & VK_IMAGE_ASPECT_DEPTH_BIT))
         return false;
      zb.z_load = true;
      zb.z_load_tiling = za.z_load_tiling;
      zb.z_load_compress = za.z_load_compress;
   }
   if (za.s_load && !zb.s_load) {
      if (!(b->render_pack_zls_elided_load & VK_IMAGE_ASPECT_STENCIL_BIT))
         return false;
      zb.s_load = true;
      zb.s_load_tiling = za.s_load_tiling;
      zb.s_load_compress = za.s_load_compress;
   }

   if (!za.z_load && zb.z_load) {
      /* An aspect elided by hk_g17p_zls_elide() with z_load == 0 may come from
       * LOAD_OP_NONE (or DONT_CARE), which did not clear or overwrite memory.
       * Refuse to merge with a later member that loads depth so the tile pass
       * cannot skip the prior DRAM load. */
      if (a->render_pack_zls_elided_aspects & VK_IMAGE_ASPECT_DEPTH_BIT)
         return false;
      za.z_load = true;
      za.z_load_tiling = zb.z_load_tiling;
      za.z_load_compress = zb.z_load_compress;
   }
   if (!za.s_load && zb.s_load) {
      if (a->render_pack_zls_elided_aspects & VK_IMAGE_ASPECT_STENCIL_BIT)
         return false;
      za.s_load = true;
      za.s_load_tiling = zb.s_load_tiling;
      za.s_load_compress = zb.s_load_compress;
   }

   if ((zs_store_diff_mask & VK_IMAGE_ASPECT_DEPTH_BIT) &&
       (za.z_store ||
        (a->render_pack_zls_elided_store & VK_IMAGE_ASPECT_DEPTH_BIT)) &&
       !zb.z_store) {
      zb.z_store = true;
      zb.z_store_tiling = za.z_store_tiling;
      zb.z_store_compress = za.z_store_compress;
   }
   if ((zs_store_diff_mask & VK_IMAGE_ASPECT_STENCIL_BIT) &&
       (za.s_store ||
        (a->render_pack_zls_elided_store & VK_IMAGE_ASPECT_STENCIL_BIT)) &&
       !zb.s_store) {
      zb.s_store = true;
      zb.s_store_tiling = za.s_store_tiling;
      zb.s_store_compress = za.s_store_compress;
   }

   const uint8_t elided =
      a->render_pack_zls_elided_store | b->render_pack_zls_elided_store;
   if (elided & VK_IMAGE_ASPECT_DEPTH_BIT)
      za.z_store = zb.z_store = true;
   if (elided & VK_IMAGE_ASPECT_STENCIL_BIT)
      za.s_store = zb.s_store = true;

   struct agx_zls_control_packed pa, pb;
   agx_pack(&pa, ZLS_CONTROL, cfg) {
      cfg = za;
   }
   agx_pack(&pb, ZLS_CONTROL, cfg) {
      cfg = zb;
   }
   return !memcmp(&pa, &pb, sizeof(pa));
}

static const struct hk_bg_eot *
full_eot_main(const struct hk_cs *cs)
{
   return cs->render_pack_has_full_programs ? &cs->render_pack_full_eot_main
                                            : &cs->cr.eot.main;
}

static const struct hk_bg_eot *
full_eot_partial(const struct hk_cs *cs)
{
   return cs->render_pack_has_full_programs ? &cs->render_pack_full_eot_partial
                                            : &cs->cr.eot.partial;
}
/* Which of the render registers two streams program differently, or NULL.
 * `b` follows `a` in the tile pass, which begins with `a`'s background. When
 * `eot_changes` is set, `b` supplies a different final end-of-tile program
 * (a colour STORE -> DONT_CARE discard or a final direct resolve), so its
 * `eot.main` resources and `process_empty_tiles` may differ from `a`'s. */
static const char *
registers_differ(const struct hk_cs *cs_a, const struct hk_cs *cs_b,
                 bool eot_changes, uint8_t zs_store_diff_mask)
{
   const struct hk_render_registers *a = &cs_a->cr;
   const struct hk_render_registers *b = &cs_b->cr;

   if (a->width != b->width || a->height != b->height ||
       a->layers != b->layers || a->zls_width != b->zls_width ||
       a->zls_height != b->zls_height ||
       a->depth_dimensions != b->depth_dimensions)
      return "dimensions";
   if ((a->isp_bgobjdepth != b->isp_bgobjdepth ||
        a->isp_bgobjvals != b->isp_bgobjvals) &&
       !background_object_unused(cs_b))
      return "background object";
   if (!zls_control_compatible(cs_a, cs_b, zs_store_diff_mask) ||
       memcmp(&a->zls_control_partial, &b->zls_control_partial,
              sizeof(a->zls_control_partial)))
      return "depth/stencil control";
   if ((!eot_changes && b->process_empty_tiles && !a->process_empty_tiles) ||
       a->whole_attachments != b->whole_attachments)
      return "tile flags";

   /* A stream that drew nothing with depth bias leaves it unset. */
   if (a->dbias_is_int != U_TRISTATE_UNSET &&
       b->dbias_is_int != U_TRISTATE_UNSET &&
       a->dbias_is_int != b->dbias_is_int)
      return "depth bias format";

   const struct hk_render_depth_state *da = effective_depth(cs_a);
   const struct hk_render_depth_state *db = effective_depth(cs_b);
   const struct hk_render_stencil_state *sa = effective_stencil(cs_a);
   const struct hk_render_stencil_state *sb = effective_stencil(cs_b);

   if (da->dimensions != db->dimensions || da->buffer != db->buffer ||
       da->meta != db->meta || da->stride != db->stride ||
       da->meta_stride != db->meta_stride || sa->buffer != sb->buffer ||
       sa->meta != sb->meta || sa->stride != sb->stride ||
       sa->meta_stride != sb->meta_stride)
      return "depth/stencil buffers";

   /* The merged packet runs `a`'s main background program (which may clear
    * while `b` loads), `a`'s partial programs, and `b`'s main end-of-tile
    * (which may differ when `eot_changes` is set). */
   if ((!eot_changes &&
        !bg_eot_resources_equal(full_eot_main(cs_a), full_eot_main(cs_b))) ||
       !bg_eot_resources_equal(&a->bg.partial, &b->bg.partial) ||
       !bg_eot_resources_equal(full_eot_partial(cs_a), full_eot_partial(cs_b)))
      return "tile program resources";
   return NULL;
}

static bool
attachment_sets_equal(const struct hk_drm_attachment_set *a,
                      const struct hk_drm_attachment_set *b)
{
   if (!a || !b || a->count > ARRAY_SIZE(a->list) ||
       b->count > ARRAY_SIZE(b->list))
      return false;
   return a->count == b->count && a->complete == b->complete &&
          !memcmp(a->list, b->list, a->count * sizeof(a->list[0]));
}

static bool
attachment_set_merge(struct hk_drm_attachment_set *dst,
                     const struct hk_drm_attachment_set *src, bool apply)
{
   if (!dst || !src || dst->count > ARRAY_SIZE(dst->list) ||
       src->count > ARRAY_SIZE(src->list))
      return false;
   struct hk_drm_attachment_set merged;
   hk_drm_attachment_set_init(&merged);
   merged.complete = dst->complete && src->complete;
   for (unsigned i = 0; i < dst->count; ++i) {
      if (!hk_drm_attachment_set_add(&merged, dst->list[i].pointer,
                                     dst->list[i].size))
         return false;
   }
   for (unsigned i = 0; i < src->count; ++i) {
      if (!hk_drm_attachment_set_add(&merged, src->list[i].pointer,
                                     src->list[i].size))
         return false;
   }
   if (apply)
      *dst = merged;
   return true;
}

static const char *
render_pack_streams_match(const struct hk_cs *a, const struct hk_cs *b,
                          bool eot_changes, bool resolving,
                          uint8_t zs_store_diff_mask)
{
   if (!a || !b)
      return "null";
   if (memcmp(&a->tib, &b->tib, sizeof(a->tib)))
      return "tilebuffer";
   if (resolving && (!a->cr.whole_attachments || !b->cr.whole_attachments))
      return "partial render area resolve";
   const char *why = registers_differ(a, b, eot_changes, zs_store_diff_mask);
   if (why)
      return why;
   /* The tile programs: when both streams elided the same untouched colour
    * attachments, the merged pass keeps the elided programs. When their
    * elision masks differ and each elided stream preserved its full
    * (unelided) tile programs before hk_g17p_elide_untouched_color() rewrote
    * them, hk_render_pack_init()/hk_render_pack_add() restore the full
    * programs so no attachment written by either member loses its load or
    * store. */
   if (a->render_pack_elided != b->render_pack_elided &&
       ((a->render_pack_elided && !a->render_pack_has_full_programs) ||
        (b->render_pack_elided && !b->render_pack_has_full_programs)))
      return "elided attachments";
   if (a->area_x1 != b->area_x1 || a->area_y1 != b->area_y1)
      return "render area";
   /* The render command sets the sample positions once. */
   if (a->has_sample_locations != b->has_sample_locations ||
       a->ppp_multisamplectl != b->ppp_multisamplectl)
      return "sample locations";
   if (resolving) {
      struct hk_drm_attachment_set merged;
      hk_drm_attachment_set_copy(&merged, &a->fragment_attachments);
      if (!attachment_set_merge(&merged, &b->fragment_attachments, false))
         return "attachment set";
   } else if (!attachment_sets_equal(&a->fragment_attachments,
                                     &b->fragment_attachments)) {
      return "attachment set";
   }
   /* When eot_changes is set or either stream carries alternate value-start
    * background programs (which may raise tile_resources.primary_bytes /
    * secondary_bytes on M5), hk_render_pack_add_ex() takes the maximum of
    * primary_bytes and secondary_bytes across members; require only the fixed
    * tilebuffer layout dimensions to match. */
   if (eot_changes || a->cclear != NULL || b->cclear != NULL) {
      if (a->tile_resources.stage != b->tile_resources.stage ||
          a->tile_resources.imageblock_bytes !=
             b->tile_resources.imageblock_bytes ||
          a->tile_resources.multisample_bytes !=
             b->tile_resources.multisample_bytes)
         return "tile resources";
   } else if (memcmp(&a->tile_resources, &b->tile_resources,
                     sizeof(a->tile_resources))) {
      return "tile resources";
   }
   return NULL;
}

const char *
hk_render_pack_streams_match(const struct hk_cs *a, const struct hk_cs *b)
{
   return render_pack_streams_match(a, b, false, false, 0);
}

/* Whether `cmd` pushed one of the attachments of `pass` as a descriptor. */
static bool
pushes_attachment(const struct hk_cmd_buffer *cmd,
                  const struct hk_render_pack_pass *pass)
{
   if (!cmd->m5_pushed_images)
      return false;
   set_foreach(cmd->m5_pushed_images, entry) {
      for (unsigned i = 0; i < HK_RENDER_PACK_SLOTS; ++i) {
         if (pass->att[i].image == entry->key)
            return true;
      }
   }
   return false;
}

bool
hk_g17p_storage_image_may_alias_buffer(const struct hk_image *image)
{
   if (!image)
      return false;
   const struct hk_device_memory *mem = image->planes[0].mem;
   if (!mem)
      return (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) != 0;
   if (mem->alias_import || mem->alias_fd || mem->vk.export_handle_types != 0)
      return true;
   /* Only narrow buffer aliasing on non-HOST_VISIBLE (device-local-only)
    * memory: on HOST_VISIBLE memory an application can bind an overlapping
    * buffer after a compressed render and populate it via CPU map without any
    * GPU buffer write (writes_buffer_mem == false), where a deferred
    * dirty/dormant decompress would overwrite host-written buffer data. On
    * non-HOST_VISIBLE memory hk_MapMemory2KHR() rejects CPU mappings and every
    * buffer write goes through GPU commands (writes_buffer_mem == true), which
    * drain dirty/dormant entries ahead of execution. */
   if (image->va_bind_tracked && !mem->host_visible) {
      return __atomic_load_n(&image->has_buf_va_alias, __ATOMIC_SEQ_CST) != 0 ||
             __atomic_load_n(&mem->buf_va_binds_all_aliased, __ATOMIC_ACQUIRE);
   }
   return p_atomic_read(&mem->has_buffer_binding) != 0;
}

static bool
hk_render_pack_g17p_storage_buf_alias(const struct hk_cmd_buffer *cmd,
                                      const struct hk_render_pack_pass *pass)
{
   if (pass) {
      const unsigned color_count =
         MIN2(pass->color_count, HK_RENDER_PACK_COLORS);
      const bool suspending =
         (pass->flags & VK_RENDERING_SUSPENDING_BIT) != 0;
      for (unsigned i = 0; i < color_count; ++i) {
         const struct hk_render_pack_att *att = &pass->att[i];
         if (!att->iview || !att->image || !att->g17p_storage_decomp ||
             att->g17p_uncompressed_eot)
            continue;
         if (att->store_op != VK_ATTACHMENT_STORE_OP_STORE && !suspending)
            continue;
         const struct hk_image *img =
            container_of(att->image, struct hk_image, vk);
         if (hk_g17p_storage_image_may_alias_buffer(img))
            return true;
      }
   }
   if (cmd) {
      if (cmd->g17p_storage.dirty.size) {
         util_dynarray_foreach(&cmd->g17p_storage.dirty,
                               struct hk_g17p_storage_dirty_entry, e) {
            if (e->image && hk_g17p_storage_image_may_alias_buffer(e->image))
               return true;
         }
      }
      if (cmd->g17p_storage.dormant_dirty.size) {
         util_dynarray_foreach(&cmd->g17p_storage.dormant_dirty,
                               struct hk_g17p_storage_dirty_entry, e) {
            if (e->image && hk_g17p_storage_image_may_alias_buffer(e->image))
               return true;
         }
      }
   }
   return false;
}

bool
hk_render_pack_pre_is_g17p_storage_safe(const struct hk_cs *pre)
{
   return pre && pre->type == HK_CS_CDM && pre->stats.calls == 0 &&
          pre->sync.kind == (HK_SYNC_GFX | HK_SYNC_GFX_MEM) &&
          (pre->sync.robust_index_pre_gfx || pre->sync.indirect_vdm_pre_gfx) &&
          !pre->g17p_storage_no_merge && !pre->sync.brl_transition &&
          !pre->as_build && !pre->calls_stream && !pre->gen1_native_rq &&
          !pre->gen1_native_fragment_rq && !pre->gen1_native_vertex_rq;
}

/* The barriers `o` follow the work of the run. */
static void
run_apply_order(struct hk_render_pack_run_state *st,
                const struct hk_render_pack_order *o)
{
   st->ordered |= (st->after & o->ordered) != 0;
   st->non_local_src |= (st->after & o->non_local_src) != 0;
   st->after = hk_render_pack_order_after(o, st->after);
}

void
hk_render_pack_run_start(struct hk_render_pack_run_state *run,
                         const struct hk_cmd_buffer *cmd,
                         const struct hk_cs *cs)
{
   if (!run)
      return;
   if (!cmd || !cs) {
      memset(run, 0, sizeof(*run));
      return;
   }
   *run = (struct hk_render_pack_run_state){
      .ordered = cs->m5_ordered,
      .non_local_src = cs->m5_non_local_src,
      .att_available = cs->m5_att_available,
      .att_local_avail_stages = cs->m5_att_local_avail_stages,
      .att_visible = cs->m5_ordered && cs->m5_att_available,
      .writes_memory = cs->m5_shader_writes_memory,
      .unsafe = cs->render_pack_unsafe,
      .pushed_attachment =
         pushes_attachment(cmd, &cmd->render_pack.tail_pass),
      .has_g17p_storage_dirty = cmd->render_pack.tail_has_g17p_storage_dirty,
      .has_g17p_storage_buf_alias =
         cmd->render_pack.tail_has_g17p_storage_dirty &&
         hk_render_pack_g17p_storage_buf_alias(cmd,
                                               &cmd->render_pack.tail_pass),
      .written_atts = cmd->render_pack.tail_written_atts,
      .after = HK_SYNC_GFX,
   };
}

static void
hk_render_pack_head_chain_replay(const struct hk_render_pack_edges *e,
                                 const struct hk_render_pack_pass *pass,
                                 bool *att_available,
                                 VkPipelineStageFlags2 *stages)
{
   if (!e || !stages || !*stages)
      return;
   for (unsigned k = 0; k < e->head_chain_count; ++k) {
      const struct hk_render_pack_head_chain_edge *edge = &e->head_chain[k];
      if ((*stages & edge->src) == 0)
         continue;
      bool promotes = edge->promotes;
      if (promotes && edge->image && pass &&
          !hk_render_pack_pass_aliases_image(pass, edge->image))
         promotes = false;
      if (promotes)
         *att_available = true;
      else
         *stages |= edge->dst_reach;
   }
   if (e->head_chain_overflow && *stages) {
      *stages = ~(VkPipelineStageFlags2)0;
      if (e->head_chain_overflow_promotes)
         *att_available = true;
   }
}

static void
run_apply_tail(struct hk_render_pack_run_state *st,
               const struct hk_cmd_buffer *a)
{
   if (!st || !a || st->tail_applied)
      return;

   const struct hk_render_pack_edges *ea = &a->render_pack;
   st->non_local_src |= ea->tail_non_local_src;
   hk_pass_merge_chain_replay(&ea->tail_chain, &st->att_available,
                              &st->att_local_avail_stages);
   st->att_available |= ea->tail_att_available;
   st->att_local_avail_stages |= ea->tail_att_local_avail_stages;
   if (ea->tail_dep == HK_M5_MERGE_DEP_ORDERED) {
      st->ordered = true;
      if (!ea->tail_att_not_visible)
         st->att_visible = true;
   }
   run_apply_order(st, &ea->tail_order);
   if (st->ordered && st->att_available)
      st->att_visible = true;
   st->tail_applied = true;
}

void
hk_render_pack_run_note_tail(struct hk_render_pack_run_state *run,
                             const struct hk_cmd_buffer *a)
{
   run_apply_tail(run, a);
}

/* Evaluate the run state once `b` (stream `bs`) follows `a` in chronological
 * barrier order: `a` tail (unless already applied ahead of timestamp-only CBs)
 * -> `b` head -> `bs` intra-CB merged barriers. */
static struct hk_render_pack_run_state
run_eval_next(const struct hk_render_pack_run_state *run,
              const struct hk_cmd_buffer *a, const struct hk_cmd_buffer *b,
              const struct hk_cs *bs)
{
   struct hk_render_pack_run_state next = *run;
   const struct hk_render_pack_edges *eb = &b->render_pack;

   run_apply_tail(&next, a);

   next.split |= eb->head_split;
   next.non_local_src |= eb->head_non_local_src;
   hk_render_pack_head_chain_replay(eb, &eb->head_pass, &next.att_available,
                                    &next.att_local_avail_stages);
   next.att_available |= eb->head_att_available;
   next.att_local_avail_stages |= eb->head_att_local_avail_stages;
   if (eb->head_dep == HK_M5_MERGE_DEP_ORDERED) {
      next.ordered = true;
      if (!eb->head_att_not_visible)
         next.att_visible = true;
      else if (eb->head_chain_count == 0 && !eb->head_chain_overflow &&
               next.att_local_avail_stages)
         next.att_available = true;
   }

   run_apply_order(&next, &eb->head_order);

   next.non_local_src |= bs->m5_non_local_src;
   hk_pass_merge_chain_replay(&bs->m5_chain, &next.att_available,
                              &next.att_local_avail_stages);
   next.att_available |= bs->m5_att_available;
   next.att_local_avail_stages |= bs->m5_att_local_avail_stages;
   if (bs->m5_ordered) {
      next.ordered = true;
      if (bs->m5_att_available)
         next.att_visible = true;
      else if (bs->m5_chain.count == 0 && !bs->m5_chain.overflow &&
               next.att_local_avail_stages)
         next.att_available = true;
   }

   if (next.ordered && next.att_available)
      next.att_visible = true;

   next.writes_memory |= bs->m5_shader_writes_memory;
   next.unsafe |= bs->render_pack_unsafe;
   next.pushed_attachment |= pushes_attachment(b, &eb->head_pass);
   next.has_g17p_storage_dirty |= eb->tail_has_g17p_storage_dirty;
   if (!next.has_g17p_storage_buf_alias && eb->tail_has_g17p_storage_dirty) {
      next.has_g17p_storage_buf_alias =
         hk_render_pack_g17p_storage_buf_alias(b, &eb->tail_pass);
   }
   next.written_atts |= eb->tail_written_atts;
   next.tail_applied = false;
   return next;
}

const char *
hk_render_pack_boundary(const struct hk_render_pack_run_state *run,
                        const struct hk_cmd_buffer *a,
                        const struct hk_cmd_buffer *b, const struct hk_cs *bs,
                        const struct hk_cs *first)
{
   if (!run || !a || !b || !bs || !first)
      return "null";

   const struct hk_render_pack_edges *ea = &a->render_pack;
   const struct hk_render_pack_edges *eb = &b->render_pack;
   if (!ea->tail)
      return "no tail";
   if (!eb->head)
      return "no head";
   if (!hk_render_pack_tail_writable(a))
      return "tail not writable";

   const uint8_t dep = MAX2(ea->tail_dep, eb->head_dep);
   if (dep >= HK_M5_MERGE_DEP_END)
      return "dependency";
   if (first->sync.usc_inval_elided &&
       (!first->agx3_vdm_barrier_ptr ||
        (first->cmd &&
         (first->cmd->usage_flags &
          VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT))))
      return "usc inval needed";

   const bool g17p_dirty =
      run->has_g17p_storage_dirty || ea->tail_has_g17p_storage_dirty;
   if (g17p_dirty) {
      if (b->g17p_storage.uses_storage_shader)
         return "g17p storage shader";
      if (eb->head_has_pregfx) {
         const bool g17p_buf_alias =
            run->has_g17p_storage_buf_alias ||
            (ea->tail_has_g17p_storage_dirty &&
             hk_render_pack_g17p_storage_buf_alias(a, &ea->tail_pass));
         if (!eb->head_pregfx_g17p_storage_safe || g17p_buf_alias)
            return "g17p storage pre-graphics";
      }
   }

   const struct hk_render_pack_run_state next = run_eval_next(run, a, b, bs);
   const bool ordered = next.ordered;
   const bool non_local_src = next.non_local_src;
   const bool att_visible = next.att_visible;
   const char *why = hk_render_pack_continues(&ea->tail_pass, &eb->head_pass,
                                              ordered, non_local_src,
                                              att_visible);
   if (why)
      return why;

   /* Load operations come before every access of a pass, so without any barrier
    * for it B's draws may read as input attachments what A left. The packed
    * render has that only in its tiles. In one command buffer, such a draw
    * splits the pass (hk_cs::stale_atts). */
   if (run->written_atts & bs->memory_input_atts)
      return "input attachment read from memory";

   /* A barrier inside a suspended and resumed pass orders its draws for memory
    * that their shaders write. In one command buffer it ends the render
    * (hk_split_pass_at_barrier()). */
   if (next.split && next.writes_memory)
      return "barrier in a resumed pass, writes memory";

   /* hk_m5_ordered_refusal() and hk_m5_ordered_draw_hazard(), over every
    * member's whole stream: none writes memory but its attachments, none of
    * their draws has a stage that runs ahead of the tile pass, and no
    * descriptor a member pushed names an attachment (descriptor sets cannot,
    * hk_render_pack_continues() requires attachment-only layouts). */
   if (ordered) {
      if (next.writes_memory)
         return "ordered, writes memory";
      if (next.unsafe)
         return "ordered, draw hazard";
      if (att_visible && next.pushed_attachment)
         return "ordered, attachment pushed as a descriptor";
   }

   bool eot_changes = false, resolving = false;
   if (eb->head_pass.color_count > HK_RENDER_PACK_COLORS)
      return "geometry";
   for (unsigned i = 0; i < eb->head_pass.color_count; ++i) {
      const struct hk_render_pack_att *y = &eb->head_pass.att[i];
      if (!y->iview)
         continue;
      if (y->resolve_mode != VK_RESOLVE_MODE_NONE)
         resolving = eot_changes = true;
      if (y->store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE)
         eot_changes = true;
   }

   uint8_t zs_store_keep_mask = 0, zs_store_drop_mask = 0;
   hk_render_pack_zs_store_masks(&eb->head_pass, &zs_store_keep_mask,
                                 &zs_store_drop_mask);

   return render_pack_streams_match(first, bs, eot_changes, resolving,
                                    zs_store_keep_mask | zs_store_drop_mask);
}

bool
hk_render_pack_post_is_heap_reset(const struct hk_cs *post)
{
   return post && post->type == HK_CS_CDM && post->stats.calls == 0 &&
          post->sync.heap_slot != 0 &&
          (post->sync.heap_reset_only ||
           post->sync.kind == (HK_SYNC_GFX | HK_SYNC_GFX_MEM)) &&
          !post->query_access && !post->query_access_untracked &&
          !post->query_access_ranges.size &&
          !post->imm_write_query_untracked &&
          !post->imm_write_query_ranges.size && !post->query_reset_pending &&
          !post->oq_pending_count && !post->oq_stamps.size;
}

bool
hk_render_pack_tail_cs_alive(const struct hk_cmd_buffer *cmd,
                             const struct hk_cs *cs)
{
   if (!cmd || !cs || list_is_empty(&cmd->control_streams))
      return false;
   if (list_last_entry(&cmd->control_streams, struct hk_cs, node) == cs)
      return true;

   /* Verify list ownership by pointer identity before dereferencing `cs`,
    * since a discarded or recycled VDM stream may no longer belong to `cmd`
    * while other control streams remain on `cmd->control_streams`. */
   bool owned = false;
   for (const struct list_head *pos = cmd->control_streams.next;
        pos != &cmd->control_streams; pos = pos->next) {
      if (list_entry(pos, const struct hk_cs, node) == cs) {
         owned = true;
         break;
      }
   }
   if (!owned)
      return false;

   const struct hk_cs *post = NULL;
   const struct hk_cs *tail =
      hk_render_pack_find_tail_vdm(cmd, &post, NULL);
   return tail == cs &&
          cs->sync.heap_slot != 0 &&
          hk_render_pack_post_is_heap_reset(post) &&
          post->sync.heap_slot == cs->sync.heap_slot;
}

const char *
hk_render_pack_pre_cs_refusal_ex(
   const struct hk_render_pack_run_state *state, const struct hk_cs *bs_pre,
   unsigned run_post, uint8_t post_heap_slots, bool post_heap_only,
   uint16_t run_vdm_kinds, const uint16_t run_vdm_tail_req[HK_SYNC_NUM_KINDS],
   const uint16_t run_post_tail_req[HK_SYNC_NUM_KINDS],
   uint16_t run_vdm_tail_req_vtx_indirect,
   uint16_t run_post_tail_req_vtx_indirect)
{
   if (!bs_pre)
      return NULL;
   if (!state || !run_vdm_tail_req || (run_post > 0 && !run_post_tail_req))
      return "null";
   const bool pre_uses_vtx_indirect =
      bs_pre->sync.vtx_indirect || bs_pre->sync.indirect_vdm_pre_gfx;
   const bool pure_buf_pregfx =
      hk_render_pack_pre_is_g17p_storage_safe(bs_pre);
   if (state->has_g17p_storage_dirty &&
       (!pure_buf_pregfx || state->has_g17p_storage_buf_alias))
      return "g17p storage pre-graphics";

   /* Every hoisted pre_cs runs before the packed render stream while every
    * earlier member's post_cs runs after it. Hoisting past an earlier post_cs
    * is only safe for pure driver pre-graphics when every earlier post_cs in
    * the run is a geometry heap-slot reset on a strictly disjoint heap slot
    * and no recorded dependency orders any earlier post_cs before bs_pre. */
   if (run_post > 0) {
      if (bs_pre->stats.calls != 0)
         return "api compute after post-graphics";
      const uint16_t post_kinds = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
      if (!post_heap_only || bs_pre->sync.kind != post_kinds)
         return "pre-graphics after post-graphics";
      if (bs_pre->sync.heap_slot &&
          (bs_pre->sync.heap_slot > 8 ||
           (post_heap_slots & BITFIELD_BIT(bs_pre->sync.heap_slot - 1))))
         return "pre-graphics after post-graphics";
      if ((bs_pre->sync.dep[HK_SYNC_CDM].prior & post_kinds) ||
          (bs_pre->sync.dep_ta[HK_SYNC_CDM].prior & post_kinds))
         return "pre-graphics after post-graphics";
      if (pre_uses_vtx_indirect &&
          (run_post_tail_req_vtx_indirect & post_kinds))
         return "pre-graphics after post-graphics";
      const uint16_t pre_full = hk_sync_stream_carry(&bs_pre->sync, bs_pre->sync.kind);
      u_foreach_bit(k, pre_full) {
         if (run_post_tail_req[k] & post_kinds)
            return "pre-graphics after post-graphics";
      }
   }

   if (bs_pre->stats.calls == 0 &&
       bs_pre->sync.kind == (HK_SYNC_GFX | HK_SYNC_GFX_MEM)) {
      /* Driver pre-graphics compute (e.g. robust-index or indirect draw prep)
       * reads application buffers before VDM runs. It may hoist past earlier
       * attachment-only renders (even when their heap shares HK_SYNC_GFX_MEM),
       * and pure buffer-only draw-prep streams (robust_index_pre_gfx /
       * indirect_vdm_pre_gfx, which read only INDEX_INPUT / DRAW_INDIRECT
       * buffers and write only private driver scratch) may also hoist past an
       * earlier unordered memory-writing render when no recorded dependency
       * orders that render before the pre-graphics stream. Callers evaluate
       * hk_render_pack_boundary() first, which refuses any ordered tail/head
       * barrier whenever writes_memory is set. */
      if (state->writes_memory && (!pure_buf_pregfx || state->ordered))
         return "pre-graphics after memory write";
      const uint16_t vdm_dep_mask =
         state->writes_memory ? run_vdm_kinds
                              : (run_vdm_kinds & ~HK_SYNC_GFX);
      if ((bs_pre->sync.dep[HK_SYNC_VDM].prior & vdm_dep_mask) ||
          (bs_pre->sync.dep_ta[HK_SYNC_VDM].prior & vdm_dep_mask) ||
          (bs_pre->sync.dep_cdm_vdm_ta.prior & vdm_dep_mask))
         return "pre-graphics depends on render";
      if (pre_uses_vtx_indirect &&
          (run_vdm_tail_req_vtx_indirect & run_vdm_kinds))
         return "pre-graphics ordered after render";
      /* Pure robust-index / indirect-VDM prep reads only DRAW_INDIRECT and
       * INDEX_INPUT (HK_SYNC_GFX | HK_SYNC_GFX_MEM | HK_SYNC_GFX_VTX_VB),
       * never vertex shader SSBOs (VTX_MEM) or UBOs (VTX_UBO). */
      const uint16_t pre_tail_kinds =
         pure_buf_pregfx
            ? (hk_sync_stream_carry(&bs_pre->sync, bs_pre->sync.kind) &
               ~(HK_SYNC_GFX_VTX_MEM | HK_SYNC_GFX_VTX_UBO))
            : bs_pre->sync.kind;
      u_foreach_bit(k, pre_tail_kinds) {
         if (run_vdm_tail_req[k] & run_vdm_kinds)
            return "pre-graphics ordered after render";
      }
      return NULL;
   }

   /* Hoisting an API compute stream ahead of earlier render members in this
    * packed run requires that earlier members only wrote attachments (no
    * buffer/SSBO writes) and that no barrier ordered those earlier renders
    * before this compute stream. */
   if (state->writes_memory)
      return "api compute after memory write";
   if ((bs_pre->sync.dep[HK_SYNC_VDM].prior & run_vdm_kinds) ||
       (bs_pre->sync.dep_ta[HK_SYNC_VDM].prior & run_vdm_kinds) ||
       (bs_pre->sync.dep_cdm_vdm_ta.prior & run_vdm_kinds))
      return "api compute depends on render";
   if (pre_uses_vtx_indirect &&
       (run_vdm_tail_req_vtx_indirect & run_vdm_kinds))
      return "api compute ordered after render";

   const uint16_t pre_full = hk_sync_stream_carry(&bs_pre->sync, bs_pre->sync.kind);
   u_foreach_bit(k, pre_full) {
      if (run_vdm_tail_req[k] & run_vdm_kinds)
         return "api compute ordered after render";
   }
   return NULL;
}

const char *
hk_render_pack_pre_cs_refusal(
   const struct hk_render_pack_run_state *state, const struct hk_cs *bs_pre,
   unsigned run_post, uint8_t post_heap_slots, bool post_heap_only,
   uint16_t run_vdm_kinds, const uint16_t run_vdm_tail_req[HK_SYNC_NUM_KINDS],
   const uint16_t run_post_tail_req[HK_SYNC_NUM_KINDS])
{
   return hk_render_pack_pre_cs_refusal_ex(
      state, bs_pre, run_post, post_heap_slots, post_heap_only, run_vdm_kinds,
      run_vdm_tail_req, run_post_tail_req, 0, 0);
}

void
hk_render_pack_run_join(struct hk_render_pack_run_state *run,
                        const struct hk_cmd_buffer *a,
                        const struct hk_cmd_buffer *b, const struct hk_cs *bs)
{
   if (!run || !a || !b || !bs)
      return;
   *run = run_eval_next(run, a, b, bs);
}

bool
hk_render_pack_array_prefix(const struct util_dynarray *a,
                            const struct util_dynarray *b,
                            const struct util_dynarray **longer)
{
   if (!a || !b || !longer)
      return false;
   const struct util_dynarray *lo = a->size <= b->size ? a : b;
   const struct util_dynarray *hi = lo == a ? b : a;
   if (lo->size && (!lo->data || !hi->data || memcmp(lo->data, hi->data, lo->size)))
      return false;
   *longer = hi;
   return true;
}

const struct hk_cs *
hk_render_pack_find_vdm(const struct hk_cmd_buffer *cmd,
                        const struct hk_cs **pre_out,
                        const struct hk_cs **post_out)
{
   if (pre_out)
      *pre_out = NULL;
   if (post_out)
      *post_out = NULL;

   if (!cmd || list_is_empty(&cmd->control_streams))
      return NULL;

   if (list_is_singular(&cmd->control_streams)) {
      const struct hk_cs *cs =
         list_first_entry(&cmd->control_streams, struct hk_cs, node);
      return cs->type == HK_CS_VDM ? cs : NULL;
   }

   const struct hk_cs *pre = NULL, *vdm = NULL, *post = NULL;
   for (const struct list_head *pos = cmd->control_streams.next;
        pos != &cmd->control_streams; pos = pos->next) {
      const struct hk_cs *s = list_entry(pos, const struct hk_cs, node);
      if (s->type == HK_CS_VDM) {
         if (vdm)
            return NULL;
         vdm = s;
      } else if (s->type == HK_CS_CDM) {
         if (!vdm) {
            if (pre)
               return NULL;
            pre = s;
         } else {
            if (post)
               return NULL;
            post = s;
         }
      } else {
         return NULL;
      }
   }

   if (!vdm)
      return NULL;
   if (pre_out)
      *pre_out = pre;
   if (post_out)
      *post_out = post;
   return vdm;
}

const struct hk_cs *
hk_render_pack_find_head_vdm(const struct hk_cmd_buffer *cmd,
                             const struct hk_cs **pre_out, bool *multi_out)
{
   if (pre_out)
      *pre_out = NULL;
   if (multi_out)
      *multi_out = false;

   if (list_is_empty(&cmd->control_streams))
      return NULL;

   const struct list_head *pos = cmd->control_streams.next;
   const struct hk_cs *first = list_entry(pos, const struct hk_cs, node);
   const struct hk_cs *pre = NULL, *vdm = NULL;
   if (first->type == HK_CS_VDM) {
      vdm = first;
   } else if (first->type == HK_CS_CDM && pos->next != &cmd->control_streams) {
      const struct hk_cs *second =
         list_entry(pos->next, const struct hk_cs, node);
      if (second->type != HK_CS_VDM)
         return NULL;
      pre = first;
      vdm = second;
   } else {
      return NULL;
   }

   if (pre_out)
      *pre_out = pre;
   if (multi_out)
      *multi_out = vdm->node.next != &cmd->control_streams;
   return vdm;
}

const struct hk_cs *
hk_render_pack_find_tail_vdm(const struct hk_cmd_buffer *cmd,
                             const struct hk_cs **post_out, bool *multi_out)
{
   if (post_out)
      *post_out = NULL;
   if (multi_out)
      *multi_out = false;

   if (list_is_empty(&cmd->control_streams))
      return NULL;

   const struct list_head *pos = cmd->control_streams.prev;
   const struct hk_cs *last = list_entry(pos, const struct hk_cs, node);
   const struct hk_cs *vdm = NULL, *post = NULL;
   if (last->type == HK_CS_VDM) {
      vdm = last;
   } else if (last->type == HK_CS_CDM && pos->prev != &cmd->control_streams) {
      const struct hk_cs *prev =
         list_entry(pos->prev, const struct hk_cs, node);
      if (prev->type != HK_CS_VDM)
         return NULL;
      vdm = prev;
      post = last;
   } else {
      return NULL;
   }

   if (post_out)
      *post_out = post;
   if (multi_out)
      *multi_out = vdm->node.prev != &cmd->control_streams;
   return vdm;
}

static const char *
hk_render_pack_aux_cdm_refusal(const struct hk_cs *cs, bool is_post,
                               bool is_first)
{
   if (cs->type != HK_CS_CDM)
      return "aux not compute";
   if (is_post) {
      if (cs->stats.calls != 0)
         return "api compute";
      if (!cs->stats.cmds)
         return "empty post-graphics";
      if (!cs->sync.heap_reset_only &&
          cs->sync.kind != (HK_SYNC_GFX | HK_SYNC_GFX_MEM))
         return "aux sync kind";
   } else if (cs->stats.calls != 0) {
      if (!is_first && cs->render_pack_compute_internal)
         return "api compute internal";
      const uint16_t allowed =
         HK_SYNC_COMPUTE | HK_SYNC_GFX_INDIRECT | HK_SYNC_GFX |
         HK_SYNC_GFX_MEM | (is_first ? HK_SYNC_XFER : 0);
      if (!cs->sync.kind || (cs->sync.kind & ~allowed))
         return "aux sync kind";
   } else if (is_first && cs->stats.cmds) {
      const uint16_t allowed =
         HK_SYNC_XFER | HK_SYNC_COMPUTE | HK_SYNC_GFX_INDIRECT | HK_SYNC_GFX |
         HK_SYNC_GFX_MEM;
      if (!cs->sync.kind || (cs->sync.kind & ~allowed))
         return "aux sync kind";
   } else if (cs->sync.kind != (HK_SYNC_GFX | HK_SYNC_GFX_MEM)) {
      return "aux sync kind";
   }
   if (cs->timestamp.start.handle || cs->timestamp.end.handle ||
       cs->unordered_start_ts || cs->g17p_timestamp_query)
      return "aux timestamp";
   if (cs->oq_pending_count || cs->oq_stamps.size)
      return "aux occlusion query";
   for (unsigned i = 0; i < ARRAY_SIZE(cs->oq_stamp); ++i) {
      if (cs->oq_stamp[i].handle)
         return "aux occlusion query";
   }
   if ((!is_post && cs->imm_writes.size) || cs->imm_write_query_untracked ||
       cs->imm_write_query_ranges.size || cs->query_access ||
       cs->query_access_untracked || cs->query_access_ranges.size ||
       cs->query_reset_pending)
      return "aux query";
   if (cs->calls_stream || cs->g18_dispatch_sealed)
      return "aux stream call";
   if (cs->gen1_native_rq || cs->gen1_native_fragment_rq ||
       cs->gen1_native_vertex_rq)
      return "aux ray query";
   /* hk_queue_submit() patches active alias sites before packing. The
    * render packet executes this CDM stream in its original BO, so a later
    * alias activation still patches the words the GPU reads. */
   if (cs->sparse_sites)
      return "aux submission patch";
   if (cs->as_build)
      return "aux acceleration structure";
   if (cs->sync.brl_transition)
      return "aux layout transition";
   return NULL;
}

static const char *
hk_render_pack_member_refusal_streams(const struct hk_cmd_buffer *cmd,
                                      bool first, const struct hk_cs **vdm_out,
                                      const struct hk_cs **pre_out,
                                      const struct hk_cs **post_out)
{
   if (vdm_out)
      *vdm_out = NULL;
   if (pre_out)
      *pre_out = NULL;
   if (post_out)
      *post_out = NULL;

   if (!cmd)
      return "null";

   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      return "secondary";

   const struct hk_cs *pre = NULL, *cs = NULL, *post = NULL;
   if (list_is_empty(&cmd->control_streams))
      return "no stream";
   if (list_is_singular(&cmd->control_streams)) {
      cs = list_first_entry(&cmd->control_streams, struct hk_cs, node);
      if (cs->type != HK_CS_VDM)
         return "compute";
   } else {
      cs = hk_render_pack_find_vdm(cmd, &pre, &post);
      if (!cs)
         return "streams";
   }

   /* Events can be observed before the submission completes; a pending or
    * unordered start stamp, a heap or a query reset carries work of its own
    * at submission. */
   if (cmd->state.uses_events)
      return "events";
   if (cmd->uses_heap && cs->sync.heap_slot == 0)
      return "geometry heap";
   if (cs->sync.heap_slot && !post)
      return "missing heap reset";
   if (cmd->sync.pending_start_ts.handle || cmd->sync.has_unordered_start_ts)
      return "start stamp";
   if (cmd->sync.has_gpu_query_reset)
      return "query reset";

   if (!cs->stats.cmds)
      return "no draws";
   const bool pass_begins_ok =
      cs->g17p_pass_begins ||
      (cmd->render_pack.head &&
       (cmd->render_pack.head_pass.flags & VK_RENDERING_RESUMING_BIT));
   const bool pass_ends_ok =
      cs->g17p_pass_ends ||
      (cmd->render_pack.tail &&
       (cmd->render_pack.tail_pass.flags & VK_RENDERING_SUSPENDING_BIT));
   if (!pass_begins_ok || !pass_ends_ok)
      return "pass edges";

   /* No query or start timestamp rides on the render, nothing calls another
    * stream, and nothing patches the stream at submission. A vertex-end or
    * fragment-end timestamp may ride on it: the packet carries it on the
    * same stamp of the merged render, which latches no earlier
    * (hk_render_pack_add()). */
   if (cs->timestamp.start.handle || cs->unordered_start_ts ||
       cs->g17p_timestamp_query)
      return "timestamp";
   if (cs->oq_pending_count || cs->oq_stamps.size)
      return "occlusion query";
   for (unsigned i = 0; i < ARRAY_SIZE(cs->oq_stamp); ++i) {
      if (cs->oq_stamp[i].handle)
         return "occlusion query";
   }
   if (cs->imm_writes.size || cs->imm_write_query_untracked ||
       cs->imm_write_query_ranges.size || cs->query_access ||
       cs->query_access_untracked || cs->query_access_ranges.size ||
       cs->query_reset_pending)
      return "query";
   if (cs->calls_stream)
      return "stream call";
   if (cs->gen1_native_rq || cs->gen1_native_fragment_rq ||
       cs->gen1_native_vertex_rq)
      return "ray query";
   if (cs->alias_sites || cs->sparse_sites)
      return "submission patch";
   if (cs->as_build)
      return "acceleration structure";
   if (cs->sync.brl_transition)
      return "layout transition";

   if (pre) {
      const char *why = hk_render_pack_aux_cdm_refusal(pre, false, first);
      if (why)
         return why;
      if (pre->sync.heap_slot && pre->sync.heap_slot != cs->sync.heap_slot)
         return "pre heap slot";
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         if (pre->sync.dep[sq].cut || pre->sync.dep_ta[sq].cut)
            return "pre in-buffer dependency";
      }
      if (pre->sync.dep_cdm_vdm_ta.cut)
         return "pre in-buffer dependency";
   }
   if (post) {
      const char *why = hk_render_pack_aux_cdm_refusal(post, true, false);
      if (why)
         return why;
      if (!post->sync.heap_slot || post->sync.heap_slot != cs->sync.heap_slot)
         return "post heap slot";
      if ((post->sync.dep[HK_SYNC_VDM].cut &&
           post->sync.dep[HK_SYNC_VDM].cut != cs) ||
          (post->sync.dep_ta[HK_SYNC_VDM].cut &&
           post->sync.dep_ta[HK_SYNC_VDM].cut != cs) ||
          (post->sync.dep_cdm_vdm_ta.cut &&
           post->sync.dep_cdm_vdm_ta.cut != cs) ||
          (post->sync.dep[HK_SYNC_CDM].cut &&
           post->sync.dep[HK_SYNC_CDM].cut != pre) ||
          (post->sync.dep_ta[HK_SYNC_CDM].cut &&
           post->sync.dep_ta[HK_SYNC_CDM].cut != pre))
         return "post in-buffer dependency";
   }

   /* The render stream has no in-buffer cut except its own pre-graphics CDM,
    * and tail requirements name nothing outside {pre, cs, post}. */
   if (cs->sync.dep[HK_SYNC_VDM].cut || cs->sync.dep_ta[HK_SYNC_VDM].cut)
      return "in-buffer dependency";
   if ((cs->sync.dep[HK_SYNC_CDM].cut &&
        cs->sync.dep[HK_SYNC_CDM].cut != pre) ||
       (cs->sync.dep_ta[HK_SYNC_CDM].cut &&
        cs->sync.dep_ta[HK_SYNC_CDM].cut != pre))
      return "in-buffer dependency";
   if (cmd->sync.def_buf_barrier_count)
      return "deferred buffer barrier";
   for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
      const struct hk_cs *vcut = cmd->sync.req[k][HK_SYNC_VDM].cut;
      if (vcut && vcut != cs)
         return "tail requirement";
      const struct hk_cs *ccut = cmd->sync.req[k][HK_SYNC_CDM].cut;
      if (ccut && ccut != pre && ccut != post)
         return "tail requirement";
   }
   if (cmd->sync.req_vtx_indirect[HK_SYNC_VDM].cut &&
       cmd->sync.req_vtx_indirect[HK_SYNC_VDM].cut != cs)
      return "tail requirement";
   if (cmd->sync.req_vtx_indirect[HK_SYNC_CDM].cut &&
       cmd->sync.req_vtx_indirect[HK_SYNC_CDM].cut != pre &&
       cmd->sync.req_vtx_indirect[HK_SYNC_CDM].cut != post)
      return "tail requirement";
   if (cmd->sync.req_cdm_vdm_ta.cut && cmd->sync.req_cdm_vdm_ta.cut != cs)
      return "tail requirement";
   util_dynarray_foreach(&cmd->sync_pass_records, struct hk_sync_pass_record,
                         rec) {
      if ((rec->first && rec->first != cs) || (rec->last && rec->last != cs))
         return "pass record";
   }

   if (vdm_out)
      *vdm_out = cs;
   if (pre_out)
      *pre_out = pre;
   if (post_out)
      *post_out = post;
   return NULL;
}

const char *
hk_render_pack_member_refusal_for(const struct hk_cmd_buffer *cmd, bool first)
{
   return hk_render_pack_member_refusal_streams(cmd, first, NULL, NULL, NULL);
}

const char *
hk_render_pack_member_refusal(const struct hk_cmd_buffer *cmd)
{
   return hk_render_pack_member_refusal_for(cmd, false);
}

const struct hk_cs *
hk_render_pack_member_streams(const struct hk_cmd_buffer *cmd, bool first,
                              const struct hk_cs **pre_out,
                              const struct hk_cs **post_out)
{
   const struct hk_cs *vdm = NULL;
   if (hk_render_pack_member_refusal_streams(cmd, first, &vdm, pre_out,
                                             post_out))
      return NULL;
   return vdm;
}

/* The packet stamps the members' timestamps take: bit 0 the vertex end,
 * bit 1 the fragment end. */
unsigned
hk_render_pack_stamp_slots(const struct hk_cs *cs)
{
   if (!cs)
      return 0;
   return (cs->timestamp.vtx_end.handle ? 1 : 0) |
          (cs->timestamp.end.handle ? 2 : 0);
}
const struct hk_cs *
hk_render_pack_member(const struct hk_cmd_buffer *cmd)
{
   return hk_render_pack_member_streams(cmd, false, NULL, NULL);
}

static const char *
hk_render_pack_vdm_stream_refusal(const struct hk_cmd_buffer *cmd,
                                  const struct hk_cs *cs, bool check_head,
                                  bool check_tail)
{
   if (!cs->stats.cmds)
      return "no draws";
   if (!cs->sync.kind)
      return "no sync kind";
   if (check_head) {
      const bool pass_begins_ok =
         cs->g17p_pass_begins ||
         (cmd->render_pack.head &&
          (cmd->render_pack.head_pass.flags & VK_RENDERING_RESUMING_BIT));
      if (!pass_begins_ok)
         return "pass edges";
   }
   if (check_tail) {
      const bool pass_ends_ok =
         cs->g17p_pass_ends ||
         (cmd->render_pack.tail &&
          (cmd->render_pack.tail_pass.flags & VK_RENDERING_SUSPENDING_BIT));
      if (!pass_ends_ok)
         return "pass edges";
   }

   if (cs->timestamp.start.handle || cs->unordered_start_ts ||
       cs->g17p_timestamp_query)
      return "timestamp";
   if (cs->oq_pending_count || cs->oq_stamps.size)
      return "occlusion query";
   for (unsigned i = 0; i < ARRAY_SIZE(cs->oq_stamp); ++i) {
      if (cs->oq_stamp[i].handle)
         return "occlusion query";
   }
   if (cs->imm_writes.size || cs->imm_write_query_untracked ||
       cs->imm_write_query_ranges.size || cs->query_access ||
       cs->query_access_untracked || cs->query_access_ranges.size ||
       cs->query_reset_pending)
      return "query";
   if (cs->calls_stream)
      return "stream call";
   if (cs->gen1_native_rq || cs->gen1_native_fragment_rq ||
       cs->gen1_native_vertex_rq)
      return "ray query";
   if (cs->alias_sites || cs->sparse_sites)
      return "submission patch";
   if (cs->as_build)
      return "acceleration structure";
   if (cs->sync.brl_transition)
      return "layout transition";
   if (cs->sync.cdm_ro_fallback.cut || cs->sync.cdm_ro_fallback.prior)
      return "cdm ro fallback";
   return NULL;
}

static bool
hk_render_pack_cut_has_kind(const struct hk_cs *cut)
{
   return !cut || cut->sync.kind != 0;
}

static bool
hk_render_pack_deferred_clear_blocks_edge(const struct hk_cmd_buffer *cmd,
                                          const struct hk_cs *cs,
                                          bool is_tail_edge)
{
   if (!cmd->state.deferred_clear_count)
      return false;
   /* Any deferred clear still pending on a tail edge has not been emitted
    * before the tail render stream and would run after (or modify) it. */
   if (is_tail_edge || !cmd->render_pack.head)
      return true;
   /* On a multi-stream head edge, pending deferred clears belong strictly to
    * the suffix after `cs` (BeginRendering already flushed any earlier clears
    * before `cs` began). Allow the head edge when no pending clear owns `cs`
    * or targets/aliases any attachment of `head_pass`. */
   for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
      const struct hk_deferred_clear *dc = &cmd->state.deferred_clear[i];
      if (dc->vdm_cs == cs || !dc->image ||
          hk_render_pack_pass_aliases_image(&cmd->render_pack.head_pass,
                                            &dc->image->vk))
         return true;
   }
   return false;
}

static const char *
hk_render_pack_edge_refusal_streams(const struct hk_cmd_buffer *cmd,
                                    bool is_tail_edge,
                                    const struct hk_cs **vdm_out,
                                    const struct hk_cs **pre_out,
                                    const struct hk_cs **post_out,
                                    bool *multi_out)
{
   if (vdm_out)
      *vdm_out = NULL;
   if (pre_out)
      *pre_out = NULL;
   if (post_out)
      *post_out = NULL;
   if (multi_out)
      *multi_out = false;

   if (!cmd)
      return "null";
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      return "secondary";
   if (likely(cmd->submit_flags & HK_CMD_SUBMIT_FLAGS_VALID)) {
      const struct hk_cmd_submit_summary *s = &cmd->submit_summary;
      if (s->sq_count[HK_SYNC_VDM] == 0 && s->sq_count[HK_SYNC_CDM] == 0)
         return "no stream";
      if (!(is_tail_edge ? s->has_tail_vdm_edge : s->has_head_vdm_edge))
         return s->has_single_stream ? "compute" : "streams";
   }
   if (list_is_empty(&cmd->control_streams))
      return "no stream";

   /* Any whole-CB member ([pre?] VDM [post?]) also has a VDM at both edges, so
    * probing the requested edge in O(1) rejects compute-only and non-VDM-edge
    * command buffers without walking control_streams in find_vdm(), and
    * distinguishes whole-CB shapes from multi-stream CBs in two pointer checks. */
   const struct hk_cs *pre = NULL, *cs = NULL, *post = NULL;
   bool multi = false;
   bool is_whole = false;
   if (is_tail_edge) {
      cs = hk_render_pack_find_tail_vdm(cmd, &post, &multi);
      if (!cs)
         return list_is_singular(&cmd->control_streams) ? "compute" : "streams";
      is_whole =
         !multi ||
         (cs->node.prev->prev == &cmd->control_streams &&
          list_entry(cs->node.prev, const struct hk_cs, node)->type ==
             HK_CS_CDM);
   } else {
      cs = hk_render_pack_find_head_vdm(cmd, &pre, &multi);
      if (!cs)
         return list_is_singular(&cmd->control_streams) ? "compute" : "streams";
      is_whole =
         !multi ||
         (cs->node.next->next == &cmd->control_streams &&
          list_entry(cs->node.next, const struct hk_cs, node)->type ==
             HK_CS_CDM);
   }

   if (cmd->state.uses_events)
      return "events";
   if (cmd->sync.pending_start_ts.handle || cmd->sync.has_unordered_start_ts)
      return "start stamp";
   if (cmd->sync.has_gpu_query_reset)
      return "query reset";

   const char *whole_why = "streams";
   if (is_whole) {
      /* Single-VDM command buffers keep the existing whole-CB path. */
      const struct hk_cs *whole_vdm = NULL, *whole_pre = NULL, *whole_post = NULL;
      whole_why = hk_render_pack_member_refusal_streams(
         cmd, is_tail_edge, &whole_vdm, &whole_pre, &whole_post);
      if (!whole_why) {
         if (vdm_out)
            *vdm_out = whole_vdm;
         if (pre_out)
            *pre_out = whole_pre;
         if (post_out)
            *post_out = whole_post;
         return NULL;
      }
      if (!multi)
         return whole_why;
   }

   if (cmd->sync.heap_pass)
      return "geometry heap";

   if (is_tail_edge) {
      if (cmd->uses_heap && cs->sync.heap_slot == 0)
         return "geometry heap";
      if (cs->sync.heap_slot && !post)
         return "missing heap reset";
      if (hk_render_pack_deferred_clear_blocks_edge(cmd, cs, true))
         return "deferred clear";
      if (post) {
         const char *why = hk_render_pack_aux_cdm_refusal(post, true, false);
         if (why)
            return why;
         if (!post->sync.heap_slot || post->sync.heap_slot != cs->sync.heap_slot)
            return "post heap slot";
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
            if (!hk_render_pack_cut_has_kind(post->sync.dep[sq].cut) ||
                !hk_render_pack_cut_has_kind(post->sync.dep_ta[sq].cut))
               return "post in-buffer dependency";
         }
         if (!hk_render_pack_cut_has_kind(post->sync.dep_cdm_vdm_ta.cut))
            return "post in-buffer dependency";
      }
      const char *why =
         hk_render_pack_vdm_stream_refusal(cmd, cs, true, true);
      if (why)
         return why;
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         if (!hk_render_pack_cut_has_kind(cs->sync.dep[sq].cut) ||
             !hk_render_pack_cut_has_kind(cs->sync.dep_ta[sq].cut))
            return "in-buffer dependency";
      }
      if (cmd->sync.def_buf_barrier_count)
         return "deferred buffer barrier";
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
            if (!hk_render_pack_cut_has_kind(cmd->sync.req[k][sq].cut))
               return "tail requirement";
         }
      }
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         if (!hk_render_pack_cut_has_kind(cmd->sync.req_vtx_indirect[sq].cut))
            return "tail requirement";
      }
      if (!hk_render_pack_cut_has_kind(cmd->sync.req_cdm_vdm_ta.cut))
         return "tail requirement";
      util_dynarray_foreach(&cmd->sync_pass_records, struct hk_sync_pass_record,
                            rec) {
         if ((rec->first == cs) != (rec->last == cs))
            return "pass record";
         if (post && (rec->first == post || rec->last == post))
            return "pass record";
      }
   } else {
      if (cmd->uses_heap && cs->sync.heap_slot == 0)
         return "geometry heap";
      if (cs->sync.heap_slot) {
         /* A head-edge VDM on a ring heap slot leaves its post-graphics heap
          * reset at the start of the suffix slice (ordered right after the
          * packed render). Require that matching pure reset immediately after
          * cs so the slot is never leaked or reset out of order. */
         if (cs->node.next == &cmd->control_streams)
            return "missing heap reset";
         const struct hk_cs *next_cs =
            list_entry(cs->node.next, const struct hk_cs, node);
         if (!hk_render_pack_post_is_heap_reset(next_cs) ||
             next_cs->sync.heap_slot != cs->sync.heap_slot)
            return "missing heap reset";
         const char *post_why =
            hk_render_pack_aux_cdm_refusal(next_cs, true, false);
         if (post_why)
            return post_why;
         if ((next_cs->sync.dep[HK_SYNC_VDM].cut &&
              next_cs->sync.dep[HK_SYNC_VDM].cut != cs) ||
             (next_cs->sync.dep_ta[HK_SYNC_VDM].cut &&
              next_cs->sync.dep_ta[HK_SYNC_VDM].cut != cs) ||
             (next_cs->sync.dep_cdm_vdm_ta.cut &&
              next_cs->sync.dep_cdm_vdm_ta.cut != cs) ||
             (next_cs->sync.dep[HK_SYNC_CDM].cut &&
              next_cs->sync.dep[HK_SYNC_CDM].cut != pre) ||
             (next_cs->sync.dep_ta[HK_SYNC_CDM].cut &&
              next_cs->sync.dep_ta[HK_SYNC_CDM].cut != pre))
            return "post in-buffer dependency";
      }
      if (hk_render_pack_deferred_clear_blocks_edge(cmd, cs, false))
         return "deferred clear";
      if (pre) {
         const char *why = hk_render_pack_aux_cdm_refusal(pre, false, false);
         if (why)
            return why;
         if (!pre->sync.kind)
            return "aux sync kind";
         if (pre->sync.heap_slot && pre->sync.heap_slot != cs->sync.heap_slot)
            return "pre heap slot";
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
            if (pre->sync.dep[sq].cut || pre->sync.dep_ta[sq].cut)
               return "pre in-buffer dependency";
         }
         if (pre->sync.dep_cdm_vdm_ta.cut)
            return "pre in-buffer dependency";
      }
      const char *why =
         hk_render_pack_vdm_stream_refusal(cmd, cs, true, true);
      if (why)
         return why;
      if (cs->sync.dep[HK_SYNC_VDM].cut || cs->sync.dep_ta[HK_SYNC_VDM].cut)
         return "in-buffer dependency";
      if ((cs->sync.dep[HK_SYNC_CDM].cut &&
           cs->sync.dep[HK_SYNC_CDM].cut != pre) ||
          (cs->sync.dep_ta[HK_SYNC_CDM].cut &&
           cs->sync.dep_ta[HK_SYNC_CDM].cut != pre))
         return "in-buffer dependency";
      util_dynarray_foreach(&cmd->sync_pass_records, struct hk_sync_pass_record,
                            rec) {
         if ((rec->first == cs) != (rec->last == cs))
            return "pass record";
         if (pre && (rec->first == pre || rec->last == pre))
            return "pass record";
      }
   }

   if (vdm_out)
      *vdm_out = cs;
   if (pre_out)
      *pre_out = pre;
   if (post_out)
      *post_out = post;
   if (multi_out)
      *multi_out = true;
   return NULL;
}

const char *
hk_render_pack_edge_refusal(const struct hk_cmd_buffer *cmd, bool is_tail_edge)
{
   return hk_render_pack_edge_refusal_streams(cmd, is_tail_edge, NULL, NULL,
                                              NULL, NULL);
}

const struct hk_cs *
hk_render_pack_edge_streams(const struct hk_cmd_buffer *cmd, bool is_tail_edge,
                            const struct hk_cs **pre_out,
                            const struct hk_cs **post_out, bool *multi_out)
{
   const struct hk_cs *vdm = NULL;
   if (hk_render_pack_edge_refusal_streams(cmd, is_tail_edge, &vdm, pre_out,
                                           post_out, multi_out))
      return NULL;
   return vdm;
}

bool
hk_render_pack_is_empty_fixup(const struct hk_cmd_buffer *cmd,
                              bool *is_resume, bool *is_suspend)
{
   if (is_resume)
      *is_resume = false;
   if (is_suspend)
      *is_suspend = false;

   if (!cmd || cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       !list_is_empty(&cmd->control_streams) || cmd->state.uses_events ||
       cmd->uses_heap || cmd->sync.pending_start_ts.handle ||
       cmd->sync.has_unordered_start_ts || cmd->sync.has_gpu_query_reset ||
       cmd->sync.stamp_copy_count || cmd->state.deferred_clear_count ||
       cmd->sync_pass_records.size != 0)
      return false;

   const bool res = cmd->render_pack.empty_resume;
   const bool susp = cmd->render_pack.empty_suspend;
   if (res == susp)
      return false;

   if (cmd->sync.def_buf_barrier_count)
      return false;
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         if (cmd->sync.req[k][sq].cut || cmd->sync.req[k][sq].prior)
            return false;
      }
      if (cmd->sync.req_vtx_indirect[sq].cut ||
          cmd->sync.req_vtx_indirect[sq].prior)
         return false;
   }
   if (cmd->sync.req_cdm_vdm_ta.cut || cmd->sync.req_cdm_vdm_ta.prior)
      return false;

   if (is_resume)
      *is_resume = res;
   if (is_suspend)
      *is_suspend = susp;
   return true;
}

bool
hk_render_pack_is_empty_bridge(const struct hk_cmd_buffer *cmd)
{
   if (!cmd || cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       !list_is_empty(&cmd->control_streams) || cmd->state.uses_events ||
       cmd->uses_heap || cmd->sync.pending_start_ts.handle ||
       cmd->sync.lead_ts.handle || cmd->sync.has_unordered_start_ts ||
       cmd->sync.has_gpu_query_reset || cmd->sync.stamp_copy_count ||
       cmd->state.deferred_clear_count ||
       cmd->sync_pass_records.size != 0 || cmd->oq_ends.size != 0 ||
       cmd->render_pack.empty_resume || cmd->render_pack.empty_suspend ||
       cmd->render_pack.head || cmd->render_pack.tail ||
       !cmd->render_pack.head_open ||
       cmd->sync.epoch != cmd->render_pack.head_epoch ||
       cmd->render_pack.head_dep >= HK_M5_MERGE_DEP_END)
      return false;

   if (cmd->sync.def_buf_barrier_count)
      return false;
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         if (cmd->sync.req[k][sq].cut)
            return false;
      }
      if (cmd->sync.req_vtx_indirect[sq].cut)
         return false;
   }
   if (cmd->sync.req_cdm_vdm_ta.cut)
      return false;

   return true;
}

bool
hk_render_pack_is_timestamp_only_cb(const struct hk_cmd_buffer *cmd,
                                    unsigned *stamp_count_out)
{
   if (stamp_count_out)
      *stamp_count_out = 0;

   if (!cmd || cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       list_is_empty(&cmd->control_streams) || cmd->state.uses_events ||
       cmd->uses_heap || cmd->sync.pending_start_ts.handle ||
       cmd->sync.lead_ts.handle || cmd->sync.has_unordered_start_ts ||
       cmd->sync.has_gpu_query_reset || cmd->sync.stamp_copy_count ||
       cmd->sync.host_flush_kinds || cmd->state.deferred_clear_count ||
       cmd->sync_pass_records.size != 0 || cmd->oq_ends.size != 0 ||
       cmd->render_pack.empty_resume || cmd->render_pack.empty_suspend ||
       cmd->render_pack.head || cmd->render_pack.tail ||
       !cmd->render_pack.head_open ||
       cmd->render_pack.head_dep >= HK_M5_MERGE_DEP_END ||
       cmd->sync.req_cdm_vdm_ta.cut)
      return false;

   unsigned stamps = 0;
   list_for_each_entry(const struct hk_cs, cs, &cmd->control_streams, node) {
      if (!hk_cs_is_bare_cdm_stamp_carrier_allow_aliases(cs) ||
          cs->timestamp.vtx_end.handle || cs->unordered_start_ts ||
          cs->g17p_timestamp_query || cs->oq_pending_count ||
          cs->oq_stamps.size || cs->calls_stream || cs->alias_sites ||
          cs->sparse_sites || cs->sync.brl_transition ||
          cs->sync.heap_reset_only)
         return false;
      for (unsigned i = 0; i < ARRAY_SIZE(cs->oq_stamp); ++i) {
         if (cs->oq_stamp[i].handle)
            return false;
      }
      stamps += 1u + hk_cs_end_alias_count(cs);
   }

   if (!stamps)
      return false;
   if (stamp_count_out)
      *stamp_count_out = stamps;
   return true;
}

static unsigned
render_pack_pass_samples(const struct hk_render_pack_pass *pass)
{
   unsigned samples = 1;
   for (unsigned s = 0; s < HK_RENDER_PACK_SLOTS; ++s)
      samples = MAX2(samples, pass->att[s].samples);
   return samples;
}

bool
hk_render_pack_ts_cb_compatible(const struct hk_cmd_buffer *tcmd,
                                const struct hk_render_pack_pass *next_pass,
                                struct hk_render_pack_run_state *state)
{
   if (!tcmd || !next_pass || !state ||
       (!hk_render_pack_is_empty_bridge(tcmd) &&
        !hk_render_pack_is_timestamp_only_cb(tcmd, NULL)))
      return false;

   const struct hk_render_pack_edges *et = &tcmd->render_pack;
   if (et->head_dep >= HK_M5_MERGE_DEP_END)
      return false;

   if (hk_render_pack_pass_aliases_va_ranges(
          next_pass, &tcmd->render_pack_undef_alias_va,
          et->head_undef_alias_overflow))
      return false;

   if (render_pack_pass_samples(next_pass) > 1) {
      if (et->head_msaa_end || et->transitions_overflow)
         return false;
      for (unsigned i = 0; i < et->transition_count; ++i) {
         if (hk_render_pack_pass_aliases_image(next_pass, et->transitions[i]))
            return false;
      }
   }

   state->non_local_src |= et->head_non_local_src;
   hk_render_pack_head_chain_replay(et, next_pass, &state->att_available,
                                    &state->att_local_avail_stages);
   state->att_available |= et->head_att_available;
   state->att_local_avail_stages |= et->head_att_local_avail_stages;
   if (et->head_dep == HK_M5_MERGE_DEP_ORDERED) {
      state->ordered = true;
      if (!et->head_att_not_visible)
         state->att_visible = true;
      else if (et->head_chain_count == 0 && !et->head_chain_overflow &&
               state->att_local_avail_stages)
         state->att_available = true;
   }
   run_apply_order(state, &et->head_order);
   if (state->ordered && state->att_available)
      state->att_visible = true;
   return true;
}

static void
render_pack_chain_add(
   struct hk_sync_dep *chain,
   const struct hk_sync_dep left[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ],
   const struct hk_sync_dep *left_cdm_vdm_ta, const struct hk_sync_dep *req,
   unsigned sq)
{
   const uint16_t chain_kinds = hk_sync_chain_kinds(req->prior);
   u_foreach_bit(k, chain_kinds) {
      hk_sync_dep_merge_prior(chain, left[k][sq].prior,
                              left[k][sq].rpack_vdm_img_bloom);
      if (left[k][sq].cut)
         chain->cut = left[k][sq].cut;
   }
   if (sq == HK_SYNC_VDM && left_cdm_vdm_ta && (chain_kinds & HK_SYNC_COMPUTE)) {
      hk_sync_dep_merge_prior(chain, left_cdm_vdm_ta->prior,
                              left_cdm_vdm_ta->rpack_vdm_img_bloom);
      if (left_cdm_vdm_ta->cut)
         chain->cut = left_cdm_vdm_ta->cut;
   }
   if (sq == HK_SYNC_VDM && (req->prior & HK_SYNC_XFER_MEM)) {
      const struct hk_sync_dep *copies = &left[util_logbase2(HK_SYNC_XFER)][sq];
      if (copies->prior & (HK_SYNC_GFX | HK_SYNC_COMPUTE))
         chain->prior |= HK_SYNC_GFX_MEM;
      if (copies->cut && (copies->cut->sync.kind & HK_SYNC_GFX_MEM))
         chain->cut = copies->cut;
   }
   if (sq == HK_SYNC_VDM && (req->prior & HK_SYNC_CHAIN_COMPUTE_MEM)) {
      u_foreach_bit(k, HK_SYNC_COMPUTE | HK_SYNC_CHAIN_COMPUTE) {
         const struct hk_sync_dep *compute = &left[k][sq];
         chain->prior |= hk_sync_vertex_prior(compute->prior);
         if (compute->cut && (compute->cut->sync.kind & HK_SYNC_GFX_MEM))
            chain->cut = compute->cut;
      }
      if (left_cdm_vdm_ta) {
         chain->prior |= hk_sync_vertex_prior(left_cdm_vdm_ta->prior);
         if (left_cdm_vdm_ta->cut &&
             (left_cdm_vdm_ta->cut->sync.kind & HK_SYNC_GFX_MEM))
            chain->cut = left_cdm_vdm_ta->cut;
      }
   }
}

/* A member's requirement with what it chains to: as the resolver does between
 * separate command buffers (hk_sync_chain_kinds(), chain_writers()), it takes
 * over what the members before it, in `left`, made its first scope wait for.
 * The cut is that of the chain alone. */
static struct hk_sync_dep
render_pack_chain(
   const struct hk_sync_dep left[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ],
   const struct hk_sync_dep *left_cdm_vdm_ta, const struct hk_sync_dep *req,
   unsigned sq)
{
   struct hk_sync_dep chain = *req;
   chain.cut = NULL;
   render_pack_chain_add(&chain, left, left_cdm_vdm_ta, req, sq);
   return chain;
}

static struct hk_sync_dep
render_pack_chain_only(
   const struct hk_sync_dep left[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ],
   const struct hk_sync_dep *left_cdm_vdm_ta, const struct hk_sync_dep *req,
   unsigned sq)
{
   struct hk_sync_dep chain = {0};
   render_pack_chain_add(&chain, left, left_cdm_vdm_ta, req, sq);
   return chain;
}

/* The images whose compute writes a member's requirement `req` orders before
 * vertex work. Those at the start of a chain are not known. */
static uint64_t
render_pack_cdm_img_bloom(const struct hk_cmd_buffer *source,
                          const struct hk_sync_dep *req,
                          const struct hk_sync_dep *chain)
{
   return chain->prior & ~req->prior ? UINT64_MAX : source->sync.cdm_img_bloom;
}

/* Adds what HK_SYNC_GFX_IMG asks of subqueue sq to the vertex half of a packet
 * whose vertex shaders read images. The resolver narrows dep_ta_img_prior to
 * the renders they can read from (ta_render_images()): by the bloom
 * of the images they read or, where those are not known, by the attachments
 * that every member excludes from descriptors. In the second case a requirement
 * that image barriers narrowed to the renders of their own images keeps that
 * bloom instead, so that the packet never waits for more than it names. */
static void
render_pack_add_vertex_images(struct hk_cs *cs, unsigned sq, uint16_t prior,
                              uint64_t vdm_img_bloom, uint64_t cdm_img_bloom)
{
   const bool known = !cs->sync.vtx_img_unsafe;
   const bool any_image = !vdm_img_bloom || vdm_img_bloom == UINT64_MAX;
   if (sq == HK_SYNC_VDM &&
       (known || (any_image && hk_sync_stream_readonly_ta_ok(&cs->sync))))
      cs->sync.dep_ta_img_prior |= prior;
   else if (sq == HK_SYNC_CDM && known && cdm_img_bloom != UINT64_MAX &&
            !(cdm_img_bloom & cs->sync.vtx_img_bloom))
      cs->sync.dep_ta_cdm_img_prior |= prior;
   else
      hk_sync_dep_merge_prior(&cs->sync.dep_ta[sq], prior, vdm_img_bloom);
}

static void
render_pack_fold_bridge_reqs(
   struct hk_cmd_buffer *packet, struct hk_cs *cs,
   const struct hk_cmd_buffer *source, const uint16_t *preceding_kinds,
   const struct hk_render_pack_suffix_sync *suffix)
{
   const uint16_t carry =
      suffix ? suffix->carry : hk_sync_full_kinds(cs->sync.kind);
   const uint16_t ta_carry =
      suffix ? suffix->ta_carry
             : (cs->sync.kind | (cs->sync.vtx_images ? HK_SYNC_GFX_IMG : 0) |
                (cs->sync.vtx_exec ? HK_SYNC_GFX_FRAG : 0) |
                hk_sync_stream_vtx_gates(&cs->sync));
   const bool vtx_indirect =
      suffix ? suffix->vtx_indirect : cs->sync.vtx_indirect;
   packet->sync.cdm_img_bloom |= source->sync.cdm_img_bloom;
   if (source->sync.used_alias_att_bloom)
      hk_sync_note_alias_att_bloom_ex(packet, source->sync.alias_att_bloom_gen,
                                      source->sync.alias_buf_img_gen);
   struct hk_sync_dep left[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];
   memcpy(left, packet->sync.req, sizeof(left));
   const struct hk_sync_dep left_cdm_vdm_ta = packet->sync.req_cdm_vdm_ta;
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         const struct hk_sync_dep *req = &source->sync.req[k][sq];
         const struct hk_sync_dep chain = render_pack_chain(
            left, BITFIELD_BIT(k) == HK_SYNC_COMPUTE ? NULL : &left_cdm_vdm_ta,
            req, sq);
         const uint64_t cdm_img_bloom =
            render_pack_cdm_img_bloom(source, req, &chain);
         if (sq == HK_SYNC_CDM && BITFIELD_BIT(k) == HK_SYNC_GFX_IMG)
            packet->sync.cdm_img_bloom |= cdm_img_bloom;
         hk_sync_dep_merge_prior(&packet->sync.req[k][sq], chain.prior,
                                 chain.rpack_vdm_img_bloom);
         if (req->cut || (sq == HK_SYNC_VDM &&
                          (chain.cut || (req->prior & *preceding_kinds))))
            packet->sync.req[k][HK_SYNC_VDM].cut = cs;
         if (carry & BITFIELD_BIT(k))
            hk_sync_dep_merge_prior(&cs->sync.dep[sq], chain.prior,
                                    chain.rpack_vdm_img_bloom);
         if (ta_carry & BITFIELD_BIT(k)) {
            if (BITFIELD_BIT(k) == HK_SYNC_GFX_IMG)
               render_pack_add_vertex_images(cs, sq, chain.prior,
                                             chain.rpack_vdm_img_bloom,
                                             cdm_img_bloom);
            else
               hk_sync_dep_merge_prior(&cs->sync.dep_ta[sq], chain.prior,
                                       chain.rpack_vdm_img_bloom);
         }
      }
      {
         const struct hk_sync_dep *ireq = &source->sync.req_vtx_indirect[sq];
         const struct hk_sync_dep ichain =
            render_pack_chain(left, &left_cdm_vdm_ta, ireq, sq);
         hk_sync_dep_merge_prior(&packet->sync.req_vtx_indirect[sq],
                                 ichain.prior, ichain.rpack_vdm_img_bloom);
         if (ireq->cut || (sq == HK_SYNC_VDM &&
                           (ichain.cut || (ireq->prior & *preceding_kinds))))
            packet->sync.req_vtx_indirect[HK_SYNC_VDM].cut = cs;
         if (vtx_indirect) {
            hk_sync_dep_merge_prior(&cs->sync.dep[sq], ichain.prior,
                                    ichain.rpack_vdm_img_bloom);
            hk_sync_dep_merge_prior(&cs->sync.dep_ta[sq], ichain.prior,
                                    ichain.rpack_vdm_img_bloom);
         }
      }
      if (sq == HK_SYNC_VDM) {
         const struct hk_sync_dep *tareq = &source->sync.req_cdm_vdm_ta;
         const struct hk_sync_dep ta_chained =
            render_pack_chain_only(left, NULL, tareq, HK_SYNC_VDM);
         const unsigned comp_k = util_logbase2(HK_SYNC_COMPUTE);
         hk_sync_dep_merge_prior(&packet->sync.req_cdm_vdm_ta, tareq->prior,
                                 tareq->rpack_vdm_img_bloom);
         if (tareq->cut || (tareq->prior & *preceding_kinds))
            packet->sync.req_cdm_vdm_ta.cut = cs;
         hk_sync_dep_merge_prior(&packet->sync.req[comp_k][HK_SYNC_VDM],
                                 ta_chained.prior,
                                 ta_chained.rpack_vdm_img_bloom);
         if (ta_chained.cut)
            packet->sync.req[comp_k][HK_SYNC_VDM].cut = cs;
         if ((carry | ta_carry) & HK_SYNC_COMPUTE) {
            struct hk_sync_dep ta_full = ta_chained;
            hk_sync_dep_merge_prior(&ta_full, tareq->prior,
                                    tareq->rpack_vdm_img_bloom);
            if (carry & HK_SYNC_COMPUTE)
               hk_sync_dep_merge_prior(&cs->sync.dep[HK_SYNC_VDM],
                                       ta_full.prior,
                                       ta_full.rpack_vdm_img_bloom);
            if (ta_carry & HK_SYNC_COMPUTE)
               hk_sync_dep_merge_prior(&cs->sync.dep_ta[HK_SYNC_VDM],
                                       ta_full.prior,
                                       ta_full.rpack_vdm_img_bloom);
         }
      }
   }
   packet->sync.buf_barrier_skipped_gfx_img |=
      source->sync.buf_barrier_skipped_gfx_img;
}

static void
render_pack_fold_bridge_clear_state(struct hk_cmd_buffer *packet,
                                    struct hk_cs *cs,
                                    const struct hk_cmd_buffer *source)
{
   packet->state.uses_events |= source->state.uses_events;
   packet->qcopy_had_untracked_host_xfer |=
      source->qcopy_had_untracked_host_xfer;
   const struct hk_cclear_state *sc = &source->cclear;
   const bool sync_hits_shaders =
      (hk_csync_stages_reaching_shaders(sc) & ~HK_CSYNC_SHADERS) != 0 ||
      sc->sync_event_overflow_gen != 0;
   if (sc->expose_all || sc->expose_range_count || sync_hits_shaders) {
      if (cs->zclear.depth.hidden_intact) {
         const struct hk_zclear_layer *l = &cs->zclear.depth.layer;
         if (sc->expose_all || (l->sync_hidden && sync_hits_shaders) ||
             hk_cclear_ranges_overlap(hk_cclear_expose_ranges_ro(sc),
                                      sc->expose_range_count, l->data.lo,
                                      l->data.hi, l->meta.lo, l->meta.hi))
            cs->zclear.depth.hidden_intact = false;
      }
      if (cs->zclear.stencil.hidden_intact) {
         const struct hk_zclear_layer *l = &cs->zclear.stencil.layer;
         if (sc->expose_all || (l->sync_hidden && sync_hits_shaders) ||
             hk_cclear_ranges_overlap(hk_cclear_expose_ranges_ro(sc),
                                      sc->expose_range_count, l->data.lo,
                                      l->data.hi, l->meta.lo, l->meta.hi))
            cs->zclear.stencil.hidden_intact = false;
      }
      if (cs->cclear && !cs->cclear_hidden_blocked) {
         if (sc->expose_all) {
            cs->cclear_hidden_blocked = true;
         } else {
            for (unsigned i = 0; i < cs->cclear->count; ++i) {
               if (!(cs->cclear->chosen_rts & BITFIELD_BIT(cs->cclear->rt[i])))
                  continue;
               const struct hk_cclear_layer *l = &cs->cclear->layers[i];
               if ((l->sync_hidden && sync_hits_shaders) ||
                   hk_cclear_ranges_overlap(hk_cclear_expose_ranges_ro(sc),
                                            sc->expose_range_count, l->lo,
                                            l->hi, l->meta_lo, l->meta_hi)) {
                  cs->cclear_hidden_blocked = true;
                  break;
               }
            }
         }
      }
   }
   if (sc->att_only_expose_all_gen)
      packet->cclear.att_only_expose_all_gen++;
   if (sc->sync_event_overflow_gen)
      packet->cclear.sync_event_overflow_gen++;
   if (source->zclear.wrote_unknown_gen)
      packet->zclear.wrote_unknown_gen++;
   for (uint8_t r = 0; r < sc->att_only_expose_count; ++r) {
      if (packet->cclear.att_only_expose_count ==
          HK_CCLEAR_ATT_ONLY_EXPOSE_RANGES) {
         packet->cclear.att_only_expose_all_gen++;
         break;
      }
      const uint8_t dst_idx = packet->cclear.att_only_expose_count++;
      packet->cclear.att_only_expose_ranges[dst_idx] =
         sc->att_only_expose_ranges[r];
      packet->cclear.att_only_expose_flags[dst_idx] =
         sc->att_only_expose_flags[r];
   }
   for (uint8_t r = 0; r < sc->sync_event_count; ++r) {
      if (packet->cclear.sync_event_count == HK_CCLEAR_SYNC_EVENTS) {
         packet->cclear.sync_event_overflow_gen++;
         break;
      }
      packet->cclear.sync_events[packet->cclear.sync_event_count++] =
         sc->sync_events[r];
   }
}

void
hk_render_pack_add_empty_bridge_suffix(
   struct hk_cmd_buffer *packet, struct hk_cs *cs,
   const struct hk_cmd_buffer *source, uint16_t *preceding_kinds,
   const struct hk_render_pack_suffix_sync *suffix)
{
   if (!packet || !cs || !source || !preceding_kinds)
      return;

   packet->sync.host_flush_kinds |= source->sync.host_flush_kinds;
   if (source->qcopy_xfer_mem_barrier_gen)
      packet->qcopy_xfer_mem_barrier_gen++;
   if (source->qcopy_xfer_exec_barrier_gen)
      packet->qcopy_xfer_exec_barrier_gen++;
   render_pack_fold_bridge_clear_state(packet, cs, source);
   render_pack_fold_bridge_reqs(packet, cs, source, preceding_kinds, suffix);
}

void
hk_render_pack_add_empty_bridge(struct hk_cmd_buffer *packet, struct hk_cs *cs,
                                const struct hk_cmd_buffer *source,
                                uint16_t *preceding_kinds)
{
   hk_render_pack_add_empty_bridge_suffix(packet, cs, source, preceding_kinds,
                                          NULL);
}

void
hk_render_pack_add_ts_cb_suffix(
   struct hk_cmd_buffer *packet, struct hk_cs *cs,
   const struct hk_cmd_buffer *source, uint16_t *preceding_kinds,
   const struct hk_render_pack_suffix_sync *suffix)
{
   if (!packet || !cs || !source || !preceding_kinds)
      return;

   cs->sync.kind |= HK_SYNC_STAMP;

   /* Preserve every prior subqueue dependency the absorbed timestamp carriers
    * waited on so the merged render's fragment completion latches no earlier
    * than any absorbed timestamp's first synchronization scope. A timestamp
    * stream is in every destination class (hk_sync_full_kinds()), so it also
    * waits for what the members before it made any class wait for. */
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      u_foreach_bit(k, hk_sync_full_kinds(HK_SYNC_STAMP)) {
         const struct hk_sync_dep *left = &packet->sync.req[k][sq];
         hk_sync_dep_merge_prior(&cs->sync.dep[sq], left->prior,
                                 left->rpack_vdm_img_bloom);
      }
   }
   hk_sync_dep_merge_prior(&cs->sync.dep[HK_SYNC_VDM],
                           packet->sync.req_cdm_vdm_ta.prior,
                           packet->sync.req_cdm_vdm_ta.rpack_vdm_img_bloom);
   list_for_each_entry(const struct hk_cs, tcs, &source->control_streams, node) {
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         hk_sync_dep_merge_prior(&cs->sync.dep[sq], tcs->sync.dep[sq].prior,
                                 tcs->sync.dep[sq].rpack_vdm_img_bloom);
      }
      hk_sync_dep_merge_prior(&cs->sync.dep[HK_SYNC_VDM],
                              tcs->sync.dep_cdm_vdm_ta.prior,
                              tcs->sync.dep_cdm_vdm_ta.rpack_vdm_img_bloom);
   }

   render_pack_fold_bridge_clear_state(packet, cs, source);
   render_pack_fold_bridge_reqs(packet, cs, source, preceding_kinds, suffix);
   if (source->qcopy_xfer_mem_barrier_gen)
      packet->qcopy_xfer_mem_barrier_gen++;
   if (source->qcopy_xfer_exec_barrier_gen)
      packet->qcopy_xfer_exec_barrier_gen++;
   *preceding_kinds |= HK_SYNC_STAMP;
}

void
hk_render_pack_add_ts_cb(struct hk_cmd_buffer *packet, struct hk_cs *cs,
                         const struct hk_cmd_buffer *source,
                         uint16_t *preceding_kinds)
{
   hk_render_pack_add_ts_cb_suffix(packet, cs, source, preceding_kinds, NULL);
}

bool
hk_render_pack_fixup_matches(const struct hk_render_pack_pass *fixup,
                             const struct hk_render_pack_pass *other)
{
   if (!fixup || !other)
      return false;
   if (memcmp(&fixup->area, &other->area, sizeof(fixup->area)) ||
       fixup->layer_count != other->layer_count ||
       fixup->view_mask != other->view_mask ||
       fixup->color_count != other->color_count ||
       fixup->color_count > HK_RENDER_PACK_COLORS || fixup->view_mask)
      return false;

   unsigned attachments = 0;
   for (unsigned i = 0; i < HK_RENDER_PACK_SLOTS; ++i) {
      if (i >= fixup->color_count && i < HK_RENDER_PACK_COLORS)
         continue;
      const struct hk_render_pack_att *x = &fixup->att[i];
      const struct hk_render_pack_att *y = &other->att[i];
      if ((x->iview != NULL) != (y->iview != NULL))
         return false;
      if (!x->iview)
         continue;
      attachments++;
      if (x->iview != y->iview || x->samples != y->samples ||
          x->store_op != y->store_op || x->resolve_mode != VK_RESOLVE_MODE_NONE ||
          y->resolve_mode != VK_RESOLVE_MODE_NONE || x->flags != y->flags ||
          x->layout != y->layout)
         return false;
   }
   return attachments > 0;
}

bool
hk_render_pack_tail_writable(const struct hk_cmd_buffer *cmd)
{
   if (!cmd)
      return false;
   return !(cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT) &&
          cmd->render_pack.terminate != NULL;
}

bool
hk_render_pack_write_tail(enum agx_chip chip, struct hk_render_pack_edges *e,
                          uint64_t target)
{
   if (!e || !e->terminate || e->linked == target)
      return false;

   if (agx_chip_is_agx2(chip)) {
      static_assert(AGX_VDM_STREAM_LINK_LENGTH <=
                       AGX_VDM_STREAM_TERMINATE_LENGTH,
                    "AGX2 stream link fits inside the terminate record");
      if (target) {
         if (target >= (UINT64_C(1) << 40))
            return false;
         uint32_t link[AGX_VDM_STREAM_LINK_LENGTH / 4];
         agx_vdm_jump(link, target);
         memcpy(e->terminate, link, sizeof(link));
      } else {
         uint32_t term[AGX_VDM_STREAM_TERMINATE_LENGTH / 4];
         agx_vdm_terminate(term);
         memcpy(e->terminate, term, sizeof(term));
      }
      e->linked = target;
      return true;
   }

   if (target) {
      struct agx_vdm_stream_link_core link;
      if (!agx_vdm_stream_link_core_pack(chip, target, &link))
         return false;
      memcpy(e->terminate, link.bytes, link.length);
   } else {
      struct agx_vdm_stream_terminate_core terminate;
      if (!agx_vdm_stream_terminate_core_pack(chip, &terminate))
         return false;
      memcpy(e->terminate, terminate.bytes, terminate.length);
   }
   e->linked = target;
   return true;
}

void
hk_render_pack_init(struct hk_cmd_buffer *packet, struct hk_cs *cs,
                    struct hk_cmd_buffer *const *members, unsigned count)
{
   if (!packet || !cs)
      return;

   struct util_dynarray resources = cs->render_resources;
   util_dynarray_clear(&resources);
   struct util_dynarray end_aliases = cs->timestamp_end_aliases;
   util_dynarray_clear(&end_aliases);

   const struct hk_cs *first = NULL;
   if (members) {
      for (unsigned m = 0; m < count; ++m) {
         if (!members[m] || list_is_empty(&members[m]->control_streams) ||
             hk_render_pack_is_timestamp_only_cb(members[m], NULL))
            continue;
         first = hk_render_pack_find_tail_vdm(members[m], NULL, NULL);
         if (!first)
            first = list_first_entry(&members[m]->control_streams, struct hk_cs,
                                     node);
         break;
      }
   }
   if (!first) {
      memset(cs, 0, sizeof(*cs));
      cs->render_resources = resources;
      cs->timestamp_end_aliases = end_aliases;
      list_inithead(&cs->node);
      cs->cmd = packet;
      hk_sync_reset(packet);
      packet->sync.masks_tracked = false;
      packet->qcopy_record_gen = 0;
      packet->qcopy_xfer_mem_barrier_gen = 0;
      packet->qcopy_xfer_exec_barrier_gen = 0;
      packet->qcopy_had_untracked_host_xfer = false;
      list_inithead(&packet->control_streams);
      return;
   }

   uint16_t kinds = 0;
   uint8_t heap_slots = 0;
   uint8_t zls_elided_all = first->render_pack_zls_elided_aspects;
   uint8_t zls_elided_any = first->render_pack_zls_elided_aspects;
   bool vtx_images = false;
   bool vtx_exec = false;
   bool vtx_mem = false;
   bool vtx_vb = false;
   bool vtx_ubo = false;
   bool vtx_indirect = false;
   bool elided_diff = false;
   bool vtx_img_unsafe = false;
   uint64_t att_bloom = 0;
   uint64_t read_img_bloom = 0;
   uint64_t vtx_img_bloom = 0;
   uint8_t att_img_dims = 0;
   bool att_img_dims_unknown = false;
   uint8_t vtx_img_dims = 0;
   bool vtx_img_full = false;
   bool has_fs = false;
   bool atts_exact = true;
   bool any_atts = false;
   struct hk_sync_att_list written_atts = {0};
   struct hk_sync_att_list excl_atts = {0};
   for (unsigned m = 0; m < count; ++m) {
      if (!members[m] || list_is_empty(&members[m]->control_streams) ||
          hk_render_pack_is_timestamp_only_cb(members[m], NULL))
         continue;
      const struct hk_cs *item =
         m == 0 ? hk_render_pack_find_tail_vdm(members[m], NULL, NULL)
         : m + 1 == count
            ? hk_render_pack_find_head_vdm(members[m], NULL, NULL)
            : hk_render_pack_find_vdm(members[m], NULL, NULL);
      if (!item)
         item = list_first_entry(&members[m]->control_streams, struct hk_cs, node);
      kinds |= item->sync.kind;
      heap_slots |= hk_sync_heap_slots(&item->sync);
      vtx_images |= item->sync.vtx_images;
      vtx_exec |= item->sync.vtx_exec;
      vtx_mem |= item->sync.vtx_mem;
      vtx_vb |= item->sync.vtx_vb;
      vtx_ubo |= item->sync.vtx_ubo;
      vtx_indirect |= item->sync.vtx_indirect;
      has_fs |= item->sync.has_fs;
      if (item->render_pack_elided != first->render_pack_elided)
         elided_diff = true;
      zls_elided_all &= item->render_pack_zls_elided_aspects;
      zls_elided_any |= item->render_pack_zls_elided_aspects;
      vtx_img_unsafe |= item->sync.vtx_img_unsafe;
      att_bloom |= item->sync.att_bloom;
      if (item->sync.att_img_dims)
         att_img_dims |= item->sync.att_img_dims;
      else if (item->sync.att_bloom)
         att_img_dims_unknown = true;
      read_img_bloom |= item->sync.read_img_bloom;
      vtx_img_bloom |= item->sync.vtx_img_bloom;
      if (item->sync.vtx_images)
         vtx_img_dims |= item->sync.vtx_img_dims ?: HK_IMG_DIM_ALL;
      vtx_img_full |= item->sync.vtx_img_full;
      /* As hk_sync_merge() joins two streams of a command buffer: the
       * packet writes what any member writes, and only what every member
       * binds in an attachment-only layout is out of reach of the vertex
       * shaders of all. A member whose writes are not known by image leaves
       * the packet's unknown. */
      if (!item->sync.atts_exact || item->sync.brl_transition ||
          item->sync.alias_image_render ||
          !hk_sync_att_list_union(&written_atts, &item->sync.written_atts))
         atts_exact = false;
      if (any_atts)
         hk_sync_att_list_intersect(&excl_atts, &item->sync.excl_atts);
      else
         excl_atts = item->sync.excl_atts;
      any_atts = true;
   }
   const uint8_t zls_restore = zls_elided_any & ~zls_elided_all;

   /* The packet keeps its own resource list across submissions; the rest of
    * the stream is the first member's, which the packet only reads. */
   memcpy(cs, first, sizeof(*cs));
   cs->render_resources = resources;
   cs->timestamp_end_aliases = end_aliases;
   /* hk_render_pack_add() gives the render each member's vertex-end and
    * fragment-end stamps, the first member's included. Copied here too, the
    * first member's stamps would already hold their slots when it is added,
    * and the packet would carry them a second time as overflow stamps that
    * hk_render_pack_runs() never counted. */
   cs->timestamp.vtx_end = (struct agx_timestamp_req){0};
   cs->timestamp.end = (struct agx_timestamp_req){0};
   cs->timestamp.end_alias_inline_count = 0;
   if (elided_diff) {
      if (first->render_pack_elided) {
         cs->cr.bg.main = first->render_pack_full_bg_main;
         cs->cr.eot.partial = first->render_pack_full_eot_partial;
      }
      cs->render_pack_elided = 0;
   }
   if (zls_restore) {
      const uint8_t first_restore =
         first->render_pack_zls_elided_aspects & zls_restore;
      if (first_restore) {
         agx_unpack(NULL, &cs->cr.zls_control, ZLS_CONTROL, cur);
         agx_unpack(NULL, &first->render_pack_full_zls_control, ZLS_CONTROL,
                    full);
         /* Preserve first's load/clear and layout/compression semantics for any
          * aspect another member touched; start z_store/s_store false because
          * first never wrote an elided aspect and hk_render_pack_add() unions
          * stores across non-elided members. */
         if (first_restore & VK_IMAGE_ASPECT_DEPTH_BIT) {
            cs->cr.depth = first->render_pack_full_depth;
            cur.z_load = full.z_load;
            cur.z_store = false;
            cur.z_load_compress = full.z_load_compress;
            cur.z_store_compress = full.z_store_compress;
            cur.z_load_tiling = full.z_load_tiling;
            cur.z_store_tiling = full.z_store_tiling;
            cur.z_format = full.z_format;
            cur.z_resolve = full.z_resolve;
         }
         if (first_restore & VK_IMAGE_ASPECT_STENCIL_BIT) {
            cs->cr.stencil = first->render_pack_full_stencil;
            cur.s_load = full.s_load;
            cur.s_store = false;
            cur.s_load_compress = full.s_load_compress;
            cur.s_store_compress = full.s_store_compress;
            cur.s_load_tiling = full.s_load_tiling;
            cur.s_store_tiling = full.s_store_tiling;
            cur.s_resolve = full.s_resolve;
         }
         agx_pack(&cs->cr.zls_control, ZLS_CONTROL, cfg) {
            cfg = cur;
         }
      }
      cs->render_pack_zls_elided_aspects = zls_elided_all;
   }

   list_inithead(&cs->node);
   cs->cmd = packet;
   /* The stream memory, and the low VDM aliases HAL200 names it through
    * (hk_g17p_vdm_alias()), belong to the first member's recording. */
   cs->stream_owner = first->cmd;
   memset(&cs->sync, 0, sizeof(cs->sync));
   cs->sync.seq = 1;
   cs->sync.kind = hk_sync_with_xfer_mem(kinds, true);
   cs->sync.packed_heap_slots = heap_slots;
   /* Whether a carried requirement reaches the vertex half depends on every
    * member, a later one included: a member's tail requirement on images
    * applies to the vertex half of every member after it that reads images
    * there, as the resolver applies it to that command buffer's own render
    * (hk_render_pack_add()). */
   cs->sync.vtx_images = vtx_images;
   cs->sync.vtx_exec = vtx_exec;
   cs->sync.vtx_mem = vtx_mem;
   cs->sync.vtx_vb = vtx_vb;
   cs->sync.vtx_ubo = vtx_ubo;
   cs->sync.vtx_indirect = vtx_indirect;
   cs->sync.vtx_img_unsafe = vtx_img_unsafe;
   cs->sync.att_bloom = att_bloom;
   cs->sync.att_img_dims = att_img_dims_unknown ? HK_IMG_DIM_ALL : att_img_dims;
   cs->sync.read_img_bloom = read_img_bloom;
   cs->sync.vtx_img_bloom = vtx_img_bloom;
   cs->sync.vtx_img_dims = vtx_img_dims;
   cs->sync.vtx_img_full = vtx_img_full;
   cs->sync.has_fs = has_fs;
   cs->sync.atts_exact = atts_exact;
   cs->sync.written_atts = written_atts;
   cs->sync.excl_atts = excl_atts;

   /* Summed or joined over the members by hk_render_pack_add(). */
   memset(&cs->stats, 0, sizeof(cs->stats));
   memset(&cs->scratch, 0, sizeof(cs->scratch));
   cs->g17p_primitive_bound = 0;
   cs->layer_zero_draws = 0;
   cs->layer_zero_unknown = false;
   cs->m5_shader_writes_memory = false;
   cs->cclear_hidden_blocked = first->cclear_hidden_blocked;
   cs->dead_clear = NULL;
   cs->eot_stored_mask = first->eot_stored_mask;
   cs->eot_full_stored_mask = first->eot_full_stored_mask;
   cs->area_origin_zero = first->area_origin_zero;
   cs->has_conditional_render = first->has_conditional_render;
   cs->subrect_z_elided = first->subrect_z_elided;
   cs->att_only_expose_mark = 0;
   cs->att_only_expose_gen = 0;
   cs->sync_event_mark = 0;
   cs->sync_event_overflow_gen = 0;
   cs->zclear_unknown_gen = 0;
   packet->cclear.att_only_expose_count = 0;
   packet->cclear.att_only_expose_watermark = 0;
   packet->cclear.att_only_expose_all_gen = 0;
   packet->cclear.sync_event_count = 0;
   packet->cclear.sync_event_watermark = 0;
   packet->cclear.sync_event_overflow_gen = 0;
   packet->cclear.dead_clears = NULL;
   packet->zclear.wrote_unknown_gen = 0;
   packet->state.uses_events = false;
   cs->m5_vertex_tps = false;
   cs->uses_sampler_heap = false;
   cs->g17p_mesh_output = false;
   cs->render_pack_unsafe = false;
   cs->render_pack_members = 0;
   cs->uses_bda = false;
   cs->writes_bda = false;
   cs->bda_mem_barrier_gen = 0;
   cs->bda_exec_barrier_gen = 0;
   packet->qcopy_record_gen = 0;
   packet->qcopy_xfer_mem_barrier_gen = 0;
   packet->qcopy_xfer_exec_barrier_gen = 0;
   packet->qcopy_had_untracked_host_xfer = false;
   memset(cs->anatomy_fs, 0, sizeof(cs->anatomy_fs));
   memset(cs->anatomy_vs, 0, sizeof(cs->anatomy_vs));
   cs->anatomy_fs_other = cs->anatomy_vs_other = 0;
   cs->anatomy_republish = cs->anatomy_vdm = cs->anatomy_vdm_new = 0;
   cs->anatomy_ppp = 0;
   memset(cs->anatomy_pass, 0, sizeof(cs->anatomy_pass));
   cs->anatomy_nomerge = cs->anatomy_zwrite = cs->anatomy_late_z = 0;

   /* One tile pass of several API instances, as an in-buffer continuation
    * makes it (hk_m5_pass_merge_begin()): no whole-pass render flags. If the
    * first member was already an in-buffer continued pass that did not
    * preserve ZLS clear loads, do not let render_pack_members > 0 re-enable
    * zclear on the packed stream. */
   if (first->m5_continued_pass && !first->zclear_continued_ok) {
      cs->zclear.depth.use = HK_ZCLEAR_USE_NONE;
      cs->zclear.stencil.use = HK_ZCLEAR_USE_NONE;
   }
   cs->m5_continued_pass = true;
   cs->zclear_continued_ok =
      !first->m5_continued_pass || first->zclear_continued_ok;

   hk_sync_reset(packet);
   /* Render-pack helpers write packet->sync.last/req directly without
    * maintaining last_mask/req_mask. */
   packet->sync.masks_tracked = false;
   list_inithead(&packet->control_streams);
   list_addtail(&cs->node, &packet->control_streams);
}

static uint64_t
saturating_add(uint64_t a, uint64_t b)
{
   return a > UINT64_MAX - b ? UINT64_MAX : a + b;
}

/* Frame anatomy only: joins a member's per-program draw counts. */
static void
add_anatomy(struct hk_cs *cs, const struct hk_cs *item)
{
   for (unsigned i = 0; i < HK_FA_FS_MAX; ++i) {
      if (!item->anatomy_fs[i].fs)
         continue;
      unsigned j = 0;
      while (j < HK_FA_FS_MAX && cs->anatomy_fs[j].fs &&
             cs->anatomy_fs[j].fs != item->anatomy_fs[i].fs)
         j++;
      if (j == HK_FA_FS_MAX) {
         cs->anatomy_fs_other += item->anatomy_fs[i].draws;
         continue;
      }
      cs->anatomy_fs[j].fs = item->anatomy_fs[i].fs;
      cs->anatomy_fs[j].draws += item->anatomy_fs[i].draws;
   }
   for (unsigned i = 0; i < HK_FA_FS_MAX; ++i) {
      if (!item->anatomy_vs[i].vs)
         continue;
      unsigned j = 0;
      while (j < HK_FA_FS_MAX && cs->anatomy_vs[j].vs &&
             cs->anatomy_vs[j].vs != item->anatomy_vs[i].vs)
         j++;
      if (j == HK_FA_FS_MAX) {
         cs->anatomy_vs_other += item->anatomy_vs[i].draws;
         continue;
      }
      cs->anatomy_vs[j].vs = item->anatomy_vs[i].vs;
      cs->anatomy_vs[j].draws += item->anatomy_vs[i].draws;
   }
   cs->anatomy_fs_other += item->anatomy_fs_other;
   cs->anatomy_vs_other += item->anatomy_vs_other;
   cs->anatomy_republish += item->anatomy_republish;
   cs->anatomy_vdm += item->anatomy_vdm;
   cs->anatomy_vdm_new += item->anatomy_vdm_new;
   cs->anatomy_ppp += item->anatomy_ppp;
   for (unsigned i = 0; i < ARRAY_SIZE(cs->anatomy_pass); ++i)
      cs->anatomy_pass[i] += item->anatomy_pass[i];
   cs->anatomy_nomerge += item->anatomy_nomerge;
   cs->anatomy_zwrite += item->anatomy_zwrite;
   cs->anatomy_late_z += item->anatomy_late_z;
}

bool
hk_render_pack_add_ex_suffix(struct hk_cmd_buffer *packet, struct hk_cs *cs,
                             const struct hk_cmd_buffer *source,
                             const struct hk_cs *item, bool first, bool last,
                             uint16_t *preceding_kinds, bool drop_lead_ts,
                             const struct hk_render_pack_suffix_sync *suffix)
{
   if (!packet || !cs || !source || !item || !preceding_kinds)
      return false;

   /* Validate and stage all fallible operations (attachment-set merge and
    * dynamic-array growth) before mutating cs, packet->sync, or
    * *preceding_kinds so failure leaves the packet untouched. */
   struct hk_drm_attachment_set merged_attachments;
   if (!first) {
      merged_attachments = cs->fragment_attachments;
      if (!attachment_set_merge(&merged_attachments,
                                &item->fragment_attachments, true))
         return false;
   }

   const unsigned orig_res_size = cs->render_resources.size;
   void *res_dst = NULL;
   if (item->render_resources.size) {
      if (!item->render_resources.data)
         return false;
      res_dst = util_dynarray_grow_bytes(&cs->render_resources, 1,
                                         item->render_resources.size);
      if (!res_dst)
         return false;
   }

   const unsigned rec_count = util_dynarray_num_elements(
      &source->sync_pass_records, struct hk_sync_pass_record);
   struct hk_sync_pass_record *rec_dst = NULL;
   if (rec_count) {
      if (!source->sync_pass_records.data) {
         cs->render_resources.size = orig_res_size;
         return false;
      }
      rec_dst = util_dynarray_grow(&packet->sync_pass_records,
                                   struct hk_sync_pass_record, rec_count);
      if (!rec_dst) {
         cs->render_resources.size = orig_res_size;
         return false;
      }
   }

   cs->render_pack_members++;
   cs->stats.calls += item->stats.calls;
   if (source->qcopy_had_untracked_host_xfer) {
      if (!packet->qcopy_had_untracked_host_xfer ||
          source->qcopy_record_gen < packet->qcopy_record_gen)
         packet->qcopy_record_gen = source->qcopy_record_gen;
      packet->qcopy_had_untracked_host_xfer = true;
   }
   if (item->uses_bda) {
      cs->uses_bda = true;
      if (packet->qcopy_xfer_mem_barrier_gen || item->bda_mem_barrier_gen) {
         cs->bda_mem_barrier_gen = MAX2(
            cs->bda_mem_barrier_gen,
            MAX2(packet->qcopy_xfer_mem_barrier_gen, 1u));
      }
   }
   if (item->writes_bda) {
      cs->writes_bda = true;
      if (packet->qcopy_xfer_exec_barrier_gen || item->bda_exec_barrier_gen) {
         cs->bda_exec_barrier_gen = MAX2(
            cs->bda_exec_barrier_gen,
            MAX2(packet->qcopy_xfer_exec_barrier_gen, 1u));
      }
   }
   if (source->qcopy_xfer_mem_barrier_gen)
      packet->qcopy_xfer_mem_barrier_gen++;
   if (source->qcopy_xfer_exec_barrier_gen)
      packet->qcopy_xfer_exec_barrier_gen++;
   cs->stats.cmds += item->stats.cmds;
   cs->stats.flushes += item->stats.flushes;
   cs->stats.merged += item->stats.merged + !first;
   cs->stats.robust_index_draws += item->stats.robust_index_draws;
   cs->stats.robust_index_dispatches += item->stats.robust_index_dispatches;
   cs->stats.robust_index_batches += item->stats.robust_index_batches;
   cs->g17p_primitive_bound =
      saturating_add(cs->g17p_primitive_bound, item->g17p_primitive_bound);
   cs->layer_zero_draws += item->layer_zero_draws;
   cs->layer_zero_unknown |= item->layer_zero_unknown;

   cs->m5_shader_writes_memory |= item->m5_shader_writes_memory;
   cs->has_conditional_render |= item->has_conditional_render;
   cs->subrect_z_elided |= item->subrect_z_elided;
   cs->area_origin_zero &= item->area_origin_zero;
   /* Validate later member CBs' storage-exposure barriers against proven-hidden
    * zclear/cclear attachments on the packed stream. */
   if (!first) {
      const struct hk_cclear_state *sc = &source->cclear;
      const bool sync_hits_shaders =
         (hk_csync_stages_reaching_shaders(sc) & ~HK_CSYNC_SHADERS) != 0 ||
         sc->sync_event_overflow_gen != 0;
      if (cs->zclear.depth.hidden_intact &&
          (sc->expose_all ||
           (cs->zclear.depth.layer.sync_hidden && sync_hits_shaders) ||
           hk_cclear_ranges_overlap(
              hk_cclear_expose_ranges_ro(sc), sc->expose_range_count,
              cs->zclear.depth.layer.data.lo, cs->zclear.depth.layer.data.hi,
              cs->zclear.depth.layer.meta.lo, cs->zclear.depth.layer.meta.hi)))
         cs->zclear.depth.hidden_intact = false;
      if (cs->zclear.stencil.hidden_intact &&
          (sc->expose_all ||
           (cs->zclear.stencil.layer.sync_hidden && sync_hits_shaders) ||
           hk_cclear_ranges_overlap(
              hk_cclear_expose_ranges_ro(sc), sc->expose_range_count,
              cs->zclear.stencil.layer.data.lo,
              cs->zclear.stencil.layer.data.hi,
              cs->zclear.stencil.layer.meta.lo,
              cs->zclear.stencil.layer.meta.hi)))
         cs->zclear.stencil.hidden_intact = false;
      if (cs->cclear && cs->cclear->chosen && cs->cclear->chosen_hidden &&
          !cs->cclear_hidden_blocked) {
         if (sc->expose_all) {
            cs->cclear_hidden_blocked = true;
         } else {
            for (unsigned i = 0; i < cs->cclear->count; ++i) {
               if (!(cs->cclear->chosen_rts & BITFIELD_BIT(cs->cclear->rt[i])))
                  continue;
               const struct hk_cclear_layer *l = &cs->cclear->layers[i];
               if ((l->sync_hidden && sync_hits_shaders) ||
                   hk_cclear_ranges_overlap(hk_cclear_expose_ranges_ro(sc),
                                            sc->expose_range_count, l->lo,
                                            l->hi, l->meta_lo, l->meta_hi)) {
                  cs->cclear_hidden_blocked = true;
                  break;
               }
            }
         }
      }
   }
   /* Propagate att-only exposure and sync-event watermarks from member CBs
    * onto the synthetic packet CB: events before `last`'s pass (including any
    * between earlier members) land before cs->*_mark; events strictly after
    * `last`'s pass land after cs->*_mark so post-consumer transitions in the
    * final CB do not block dead-clear stripping. */
   {
      packet->state.uses_events |= source->state.uses_events;
      const struct hk_cclear_state *sc = &source->cclear;
      const uint8_t pre_end =
         last ? MIN2(item->att_only_expose_mark, sc->att_only_expose_count)
              : sc->att_only_expose_count;
      const uint8_t pre_sync_end =
         last ? MIN2(item->sync_event_mark, sc->sync_event_count)
              : sc->sync_event_count;
      if ((last ? item->att_only_expose_gen : sc->att_only_expose_all_gen) != 0)
         packet->cclear.att_only_expose_all_gen++;
      if ((last ? item->sync_event_overflow_gen : sc->sync_event_overflow_gen) !=
          0)
         packet->cclear.sync_event_overflow_gen++;
      if ((last ? item->zclear_unknown_gen : source->zclear.wrote_unknown_gen) !=
          0)
         packet->zclear.wrote_unknown_gen++;
      for (uint8_t r = 0; r < pre_end; ++r) {
         if (packet->cclear.att_only_expose_count ==
             HK_CCLEAR_ATT_ONLY_EXPOSE_RANGES) {
            packet->cclear.att_only_expose_all_gen++;
            break;
         }
         const uint8_t dst_idx = packet->cclear.att_only_expose_count++;
         packet->cclear.att_only_expose_ranges[dst_idx] =
            sc->att_only_expose_ranges[r];
         packet->cclear.att_only_expose_flags[dst_idx] =
            sc->att_only_expose_flags[r];
      }
      for (uint8_t r = 0; r < pre_sync_end; ++r) {
         if (packet->cclear.sync_event_count == HK_CCLEAR_SYNC_EVENTS) {
            packet->cclear.sync_event_overflow_gen++;
            break;
         }
         packet->cclear.sync_events[packet->cclear.sync_event_count++] =
            sc->sync_events[r];
      }
      if (last) {
         cs->att_only_expose_mark = packet->cclear.att_only_expose_count;
         cs->att_only_expose_gen = packet->cclear.att_only_expose_all_gen;
         cs->sync_event_mark = packet->cclear.sync_event_count;
         cs->sync_event_overflow_gen = packet->cclear.sync_event_overflow_gen;
         cs->zclear_unknown_gen = packet->zclear.wrote_unknown_gen;
         if (sc->att_only_expose_all_gen > item->att_only_expose_gen)
            packet->cclear.att_only_expose_all_gen++;
         if (sc->sync_event_overflow_gen > item->sync_event_overflow_gen)
            packet->cclear.sync_event_overflow_gen++;
         if (source->zclear.wrote_unknown_gen > item->zclear_unknown_gen)
            packet->zclear.wrote_unknown_gen++;
         for (uint8_t r = pre_end; r < sc->att_only_expose_count; ++r) {
            if (packet->cclear.att_only_expose_count ==
                HK_CCLEAR_ATT_ONLY_EXPOSE_RANGES) {
               packet->cclear.att_only_expose_all_gen++;
               break;
            }
            const uint8_t dst_idx = packet->cclear.att_only_expose_count++;
            packet->cclear.att_only_expose_ranges[dst_idx] =
               sc->att_only_expose_ranges[r];
            packet->cclear.att_only_expose_flags[dst_idx] =
               sc->att_only_expose_flags[r];
         }
         for (uint8_t r = pre_sync_end; r < sc->sync_event_count; ++r) {
            if (packet->cclear.sync_event_count == HK_CCLEAR_SYNC_EVENTS) {
               packet->cclear.sync_event_overflow_gen++;
               break;
            }
            packet->cclear.sync_events[packet->cclear.sync_event_count++] =
               sc->sync_events[r];
         }
      }
   }
   cs->m5_vertex_tps |= item->m5_vertex_tps;
   cs->uses_sampler_heap |= item->uses_sampler_heap;
   cs->g17p_mesh_output |= item->g17p_mesh_output;
   cs->render_pack_unsafe |= item->render_pack_unsafe;
   cs->scratch.vs.main |= item->scratch.vs.main;
   cs->scratch.vs.preamble |= item->scratch.vs.preamble;
   cs->scratch.fs.main |= item->scratch.fs.main;
   cs->scratch.fs.preamble |= item->scratch.fs.preamble;
   if (cs->cr.dbias_is_int == U_TRISTATE_UNSET)
      cs->cr.dbias_is_int = item->cr.dbias_is_int;
   cs->cr.process_empty_tiles |= item->cr.process_empty_tiles;
   cs->cr.split_empty_tiles |= item->cr.split_empty_tiles;
   cs->tile_resources.primary_bytes =
      MAX2(cs->tile_resources.primary_bytes, item->tile_resources.primary_bytes);
   cs->tile_resources.secondary_bytes =
      MAX2(cs->tile_resources.secondary_bytes,
           item->tile_resources.secondary_bytes);
   hk_g18_merge_render_resources(&cs->g18_render_resources,
                                 &item->g18_render_resources);
   if (memcmp(&cs->cr.zls_control, &item->cr.zls_control,
              sizeof(cs->cr.zls_control))) {
      agx_unpack(NULL, &cs->cr.zls_control, ZLS_CONTROL, za);
      agx_unpack(NULL, &item->cr.zls_control, ZLS_CONTROL, zb);
      za.z_store |= zb.z_store;
      za.s_store |= zb.s_store;
      agx_pack(&cs->cr.zls_control, ZLS_CONTROL, cfg) {
         cfg = za;
      }
   }
   if (last) {
      /* The last instance stores or resolves the attachments, as the final
       * instance of an in-buffer continuation does. When members differed in
       * untouched-RT elision (hk_render_pack_init() cleared
       * cs->render_pack_elided), restore the unelided end-of-tile program so
       * no earlier member's write is lost. */
      cs->cr.eot.main =
         item->render_pack_elided != cs->render_pack_elided
            ? item->render_pack_full_eot_main
            : item->cr.eot.main;
      if (item->render_pack_elided != cs->render_pack_elided) {
         cs->eot_stored_mask = item->eot_stored_mask | item->render_pack_elided;
         cs->eot_full_stored_mask =
            item->eot_full_stored_mask |
            (cs->eot_full_stored_mask & item->render_pack_elided);
      } else {
         cs->eot_stored_mask = item->eot_stored_mask;
         cs->eot_full_stored_mask = item->eot_full_stored_mask;
      }
      uint8_t zs_drop = 0;
      hk_render_pack_zs_store_masks(&source->render_pack.head_pass, NULL,
                                    &zs_drop);
      zs_drop &= ~cs->render_pack_zls_elided_aspects;
      if (zs_drop &&
          (item->render_pack_zls_elided_aspects ||
           memcmp(&cs->cr.zls_control, &item->cr.zls_control,
                  sizeof(cs->cr.zls_control)) != 0)) {
         const struct agx_zls_control_packed ctrl_b =
            effective_zls_control(item);
         agx_unpack(NULL, &cs->cr.zls_control, ZLS_CONTROL, za);
         agx_unpack(NULL, &ctrl_b, ZLS_CONTROL, zb);
         bool changed = false;
         if ((zs_drop & VK_IMAGE_ASPECT_DEPTH_BIT) && za.z_store != zb.z_store) {
            za.z_store = zb.z_store;
            changed = true;
         }
         if ((zs_drop & VK_IMAGE_ASPECT_STENCIL_BIT) &&
             za.s_store != zb.s_store) {
            za.s_store = zb.s_store;
            changed = true;
         }
         if (changed) {
            agx_pack(&cs->cr.zls_control, ZLS_CONTROL, cfg) {
               cfg = za;
            }
         }
      }
      cs->g17p_pass_ends = item->g17p_pass_ends;
   }
   if (!first)
      cs->fragment_attachments = merged_attachments;

   const bool strip_lead_ts = drop_lead_ts && item->sync.lead_ts_defer;

   /* A member's vertex-end or fragment-end timestamp becomes the merged
    * render's: its vertex half ends after the member's vertex work, its
    * fragment half after the member's fragment work, and the packet waits
    * for everything the member waited for. A run holds at most one of each
    * (hk_render_pack_stamp_slots()). */
   if (item->timestamp.vtx_end.handle && !strip_lead_ts)
      cs->timestamp.vtx_end = item->timestamp.vtx_end;
   if (item->timestamp.end.handle)
      cs->timestamp.end = item->timestamp.end;
   add_anatomy(cs, item);

   /* The kernel folds the list into one demand with a per-field maximum, so
    * the union of the members' lists is the merged render's. */
   if (res_dst)
      memcpy(res_dst, item->render_resources.data, item->render_resources.size);

   /* A packet waits for everything any member waits for. The members after
    * one wait for its tail, as separate command buffers would: the resolver
    * applies a carried requirement to each destination class of a stream,
    * the whole render's (hk_sync_full_kinds()) and its vertex half's (its
    * kinds and, if any member draws with image-reading pre-rasterization
    * shaders, the image class: hk_render_pack_init()). A tail that names a
    * member makes later command buffers wait for the packet; so does a
    * prior-only render tail of a kind an earlier member already ran, or one
    * that chains to the tail of an earlier member that does. */
   const bool single_vdm_cb =
      hk_render_pack_find_vdm(source, NULL, NULL) == item;
   const bool has_prefix =
      first && !single_vdm_cb && item->node.prev != &source->control_streams;
   const bool has_suffix =
      last && !single_vdm_cb && item->node.next != &source->control_streams;
   const uint16_t carry =
      suffix ? suffix->carry : hk_sync_full_kinds(cs->sync.kind);
   const uint16_t ta_carry =
      suffix ? suffix->ta_carry
             : (cs->sync.kind | (cs->sync.vtx_images ? HK_SYNC_GFX_IMG : 0) |
                (cs->sync.vtx_exec ? HK_SYNC_GFX_FRAG : 0) |
                hk_sync_stream_vtx_gates(&cs->sync));
   const bool vtx_indirect =
      suffix ? suffix->vtx_indirect : cs->sync.vtx_indirect;
   cs->sync.dep_ta_cdm_img_prior |= item->sync.dep_ta_cdm_img_prior;
   packet->sync.cdm_img_bloom |= source->sync.cdm_img_bloom;
   if (source->sync.used_alias_att_bloom)
      hk_sync_note_alias_att_bloom_ex(packet, source->sync.alias_att_bloom_gen,
                                      source->sync.alias_buf_img_gen);
   uint16_t prefix_last_kind[HK_SYNC_NUM_SQ] = {0};
   if (first && has_prefix && !last) {
      list_for_each_entry(const struct hk_cs, it, &source->control_streams,
                          node) {
         if (it == item)
            break;
         if (it->sync.kind)
            prefix_last_kind[hk_sync_sq(it)] = it->sync.kind;
      }
   }
   struct hk_sync_dep left[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];
   memcpy(left, packet->sync.req, sizeof(left));
   const struct hk_sync_dep left_cdm_vdm_ta = packet->sync.req_cdm_vdm_ta;
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      /* What the member itself waits for chains to the tails of the members
       * before it, like its own tail below. Of what that names, the packet
       * waits for the work before it. hk_render_pack_boundary() has ordered
       * the members. */
      const struct hk_sync_dep whole =
         render_pack_chain(left, &left_cdm_vdm_ta, &item->sync.dep[sq], sq);
      hk_sync_dep_merge_prior(&cs->sync.dep[sq], whole.prior,
                              whole.rpack_vdm_img_bloom);
      const struct hk_sync_dep ta = {
         .prior = strip_lead_ts ? item->sync.lead_ts_saved_dep_ta_prior[sq]
                                : item->sync.dep_ta[sq].prior,
         .rpack_vdm_img_bloom = strip_lead_ts
                                   ? item->sync.lead_ts_saved_dep_ta_bloom[sq]
                                   : item->sync.dep_ta[sq].rpack_vdm_img_bloom,
      };
      const struct hk_sync_dep vertex =
         render_pack_chain(left, &left_cdm_vdm_ta, &ta, sq);
      hk_sync_dep_merge_prior(&cs->sync.dep_ta[sq], vertex.prior,
                              vertex.rpack_vdm_img_bloom);
      if (sq == HK_SYNC_VDM) {
         /* Not for dep_ta_cdm_img_prior: the barriers behind it name images
          * that the vertex shaders do not read, whatever they chain to. */
         const struct hk_sync_dep images = {
            .prior = item->sync.dep_ta_img_prior,
            .rpack_vdm_img_bloom = UINT64_MAX,
         };
         cs->sync.dep_ta_img_prior |=
            render_pack_chain(left, &left_cdm_vdm_ta, &images, sq).prior;
      }
      /* For a multi-stream tail edge (first member with prefix streams emitted
       * before this packet), in-buffer cuts into the prefix become prior waits
       * against the prefix slice. */
      if (first && has_prefix) {
         if (item->sync.dep[sq].cut)
            hk_sync_dep_merge_prior(&cs->sync.dep[sq],
                                    item->sync.dep[sq].cut->sync.kind,
                                    UINT64_MAX);
         if (item->sync.dep_ta[sq].cut)
            hk_sync_dep_merge_prior(&cs->sync.dep_ta[sq],
                                    item->sync.dep_ta[sq].cut->sync.kind,
                                    UINT64_MAX);
         if (sq == HK_SYNC_VDM && item->sync.vtx_dim_vdm_fallback)
            cs->sync.dep_ta_img_prior |=
               item->sync.vtx_dim_vdm_fallback->sync.kind;
      }
      if (has_suffix)
         continue;
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         const struct hk_sync_dep *req = &source->sync.req[k][sq];
         const struct hk_sync_dep chain = render_pack_chain(
            left, BITFIELD_BIT(k) == HK_SYNC_COMPUTE ? NULL : &left_cdm_vdm_ta,
            req, sq);
         const uint64_t cdm_img_bloom =
            render_pack_cdm_img_bloom(source, req, &chain);
         if (sq == HK_SYNC_CDM && BITFIELD_BIT(k) == HK_SYNC_GFX_IMG)
            packet->sync.cdm_img_bloom |= cdm_img_bloom;
         hk_sync_dep_merge_prior(&packet->sync.req[k][sq], chain.prior,
                                 chain.rpack_vdm_img_bloom);
         if (sq == HK_SYNC_VDM &&
             (req->cut == item || chain.cut || (req->prior & *preceding_kinds)))
            packet->sync.req[k][sq].cut = cs;
         if (last)
            continue;
         uint16_t req_prior = chain.prior;
         uint64_t req_bloom = chain.rpack_vdm_img_bloom;
         if (first && has_prefix && req->cut) {
            /* A trailing barrier on a multi-stream tail edge (for example an
             * unrelated VkImageMemoryBarrier2 targeting a prefix pass's
             * attachment) may set req->cut to `item` (or a prefix stream) with
             * req->prior == 0. Preserve the wait against the prefix stream on
             * `sq` for the packet (including shared 2-stream CBs with no
             * intervening middle slice). */
            uint16_t cut_kind = 0;
            if (req->cut->sync.seq < item->sync.seq ||
                (req->cut->sync.seq == item->sync.seq &&
                 req->cut->sync.pre_seq < item->sync.pre_seq))
               cut_kind = req->cut->sync.kind;
            else
               cut_kind = prefix_last_kind[sq];
            if (cut_kind) {
               req_prior |= cut_kind;
               req_bloom = UINT64_MAX;
            }
         }
         if (carry & BITFIELD_BIT(k))
            hk_sync_dep_merge_prior(&cs->sync.dep[sq], req_prior, req_bloom);
         if (ta_carry & BITFIELD_BIT(k)) {
            if (BITFIELD_BIT(k) == HK_SYNC_GFX_IMG)
               render_pack_add_vertex_images(cs, sq, req_prior, req_bloom,
                                             cdm_img_bloom);
            else
               hk_sync_dep_merge_prior(&cs->sync.dep_ta[sq], req_prior,
                                       req_bloom);
         }
      }
      {
         const struct hk_sync_dep *ireq = &source->sync.req_vtx_indirect[sq];
         const struct hk_sync_dep ichain =
            render_pack_chain(left, &left_cdm_vdm_ta, ireq, sq);
         hk_sync_dep_merge_prior(&packet->sync.req_vtx_indirect[sq],
                                 ichain.prior, ichain.rpack_vdm_img_bloom);
         if (sq == HK_SYNC_VDM &&
             (ireq->cut == item || ichain.cut ||
              (ireq->prior & *preceding_kinds)))
            packet->sync.req_vtx_indirect[sq].cut = cs;
         if (!last && vtx_indirect) {
            uint16_t ireq_prior = ichain.prior;
            uint64_t ireq_bloom = ichain.rpack_vdm_img_bloom;
            if (first && has_prefix && ireq->cut) {
               uint16_t cut_kind = 0;
               if (ireq->cut->sync.seq < item->sync.seq ||
                   (ireq->cut->sync.seq == item->sync.seq &&
                    ireq->cut->sync.pre_seq < item->sync.pre_seq))
                  cut_kind = ireq->cut->sync.kind;
               else
                  cut_kind = prefix_last_kind[sq];
               if (cut_kind) {
                  ireq_prior |= cut_kind;
                  ireq_bloom = UINT64_MAX;
               }
            }
            hk_sync_dep_merge_prior(&cs->sync.dep[sq], ireq_prior, ireq_bloom);
            hk_sync_dep_merge_prior(&cs->sync.dep_ta[sq], ireq_prior,
                                    ireq_bloom);
         }
      }
      if (sq == HK_SYNC_VDM) {
         const struct hk_sync_dep *tareq = &source->sync.req_cdm_vdm_ta;
         const struct hk_sync_dep ta_chained =
            render_pack_chain_only(left, NULL, tareq, HK_SYNC_VDM);
         const unsigned comp_k = util_logbase2(HK_SYNC_COMPUTE);
         hk_sync_dep_merge_prior(&packet->sync.req_cdm_vdm_ta, tareq->prior,
                                 tareq->rpack_vdm_img_bloom);
         if (tareq->cut == item || (tareq->prior & *preceding_kinds))
            packet->sync.req_cdm_vdm_ta.cut = cs;
         hk_sync_dep_merge_prior(&packet->sync.req[comp_k][HK_SYNC_VDM],
                                 ta_chained.prior,
                                 ta_chained.rpack_vdm_img_bloom);
         if (ta_chained.cut)
            packet->sync.req[comp_k][HK_SYNC_VDM].cut = cs;
         if (!last && ((carry | ta_carry) & HK_SYNC_COMPUTE)) {
            struct hk_sync_dep ta_full = ta_chained;
            hk_sync_dep_merge_prior(&ta_full, tareq->prior,
                                    tareq->rpack_vdm_img_bloom);
            if (first && has_prefix && tareq->cut) {
               uint16_t cut_kind = 0;
               if (tareq->cut->sync.seq < item->sync.seq ||
                   (tareq->cut->sync.seq == item->sync.seq &&
                    tareq->cut->sync.pre_seq < item->sync.pre_seq))
                  cut_kind = tareq->cut->sync.kind;
               else
                  cut_kind = prefix_last_kind[HK_SYNC_VDM];
               if (cut_kind)
                  hk_sync_dep_merge_prior(&ta_full, cut_kind, UINT64_MAX);
            }
            if (carry & HK_SYNC_COMPUTE)
               hk_sync_dep_merge_prior(&cs->sync.dep[HK_SYNC_VDM],
                                       ta_full.prior,
                                       ta_full.rpack_vdm_img_bloom);
            if (ta_carry & HK_SYNC_COMPUTE)
               hk_sync_dep_merge_prior(&cs->sync.dep_ta[HK_SYNC_VDM],
                                       ta_full.prior,
                                       ta_full.rpack_vdm_img_bloom);
         }
      }
   }
   packet->sync.buf_barrier_skipped_gfx_img |=
      source->sync.buf_barrier_skipped_gfx_img;
   *preceding_kinds |= item->sync.kind;

   /* Tile footprints: a later command buffer that shares a tile with any
    * member waits for the packet. Hazards between the members are inside
    * the one tile pass. For multi-stream command buffers, only records
    * belonging to `item` move to the packet; prefix/suffix slices keep theirs. */
   if (rec_dst) {
      const struct hk_sync_pass_record *src_recs =
         source->sync_pass_records.data;
      unsigned out_i = 0;
      for (unsigned i = 0; i < rec_count; ++i) {
         if ((has_prefix || has_suffix) &&
             (src_recs[i].first != item || src_recs[i].last != item))
            continue;
         rec_dst[out_i++] = (struct hk_sync_pass_record){
            .fp = src_recs[i].fp,
            .first = src_recs[i].first ? cs : NULL,
            .last = src_recs[i].last ? cs : NULL,
            .tile_bloom = src_recs[i].tile_bloom,
         };
      }
      packet->sync_pass_records.size -=
         (rec_count - out_i) * sizeof(struct hk_sync_pass_record);
   }
   return true;
}

bool
hk_render_pack_add_ex(struct hk_cmd_buffer *packet, struct hk_cs *cs,
                      const struct hk_cmd_buffer *source,
                      const struct hk_cs *item, bool first, bool last,
                      uint16_t *preceding_kinds, bool drop_lead_ts)
{
   return hk_render_pack_add_ex_suffix(packet, cs, source, item, first, last,
                                       preceding_kinds, drop_lead_ts, NULL);
}

bool
hk_render_pack_add(struct hk_cmd_buffer *packet, struct hk_cs *cs,
                   const struct hk_cmd_buffer *source, const struct hk_cs *item,
                   bool first, bool last, uint16_t *preceding_kinds)
{
   return hk_render_pack_add_ex(packet, cs, source, item, first, last,
                                preceding_kinds, false);
}

static struct hk_cs *
later_cdm_cut(struct hk_cs *a, struct hk_cs *b)
{
   return b && (!a || a->sync.seq < b->sync.seq) ? b : a;
}

struct hk_cs *
hk_render_pack_pre_cdm_cut(const struct hk_cmd_buffer *packet,
                           const struct hk_cs *pre,
                           struct hk_cs *const last[HK_SYNC_NUM_KINDS])
{
   if (!packet || !pre || !last)
      return NULL;

   struct hk_cs *cut = NULL;
   const uint16_t prior = pre->sync.dep[HK_SYNC_CDM].prior |
                          pre->sync.dep_ta[HK_SYNC_CDM].prior;
   u_foreach_bit(k, prior)
      cut = later_cdm_cut(cut, last[k]);
   u_foreach_bit(k, hk_sync_stream_carry(&pre->sync, pre->sync.kind))
      cut = later_cdm_cut(cut, packet->sync.req[k][HK_SYNC_CDM].cut);
   if (pre->sync.vtx_indirect)
      cut = later_cdm_cut(cut, packet->sync.req_vtx_indirect[HK_SYNC_CDM].cut);
   return cut;
}

void
hk_render_pack_add_cdm_tail(struct hk_cmd_buffer *packet,
                            const struct hk_cmd_buffer *source,
                            const struct hk_cs *pre, const struct hk_cs *post,
                            struct hk_cs *packed_pre, struct hk_cs *packed_post,
                            struct hk_cs *last[HK_SYNC_NUM_KINDS])
{
   if (!packet || !source || !last)
      return;

   /* Like the submit resolver, resolve prior kinds against earlier members
    * only, and chain to what those left. The explicit cut can name this
    * member's pre or post stream. Choose the latest required stream in packed
    * order, where all pre streams precede the render and all post streams
    * follow it. */
   struct hk_cs *left[HK_SYNC_NUM_KINDS];
   for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k)
      left[k] = packet->sync.req[k][HK_SYNC_CDM].cut;
   for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
      const struct hk_sync_dep *src = &source->sync.req[k][HK_SYNC_CDM];
      struct hk_cs **cut = &packet->sync.req[k][HK_SYNC_CDM].cut;
      if (src->cut) {
         struct hk_cs *mapped = NULL;
         if (pre && src->cut == pre)
            mapped = packed_pre;
         else if (post && src->cut == post)
            mapped = packed_post;
         if (mapped)
            *cut = later_cdm_cut(*cut, mapped);
      }
      u_foreach_bit(kind, src->prior)
         *cut = later_cdm_cut(*cut, last[kind]);
      u_foreach_bit(kind, hk_sync_chain_kinds(src->prior))
         *cut = later_cdm_cut(*cut, left[kind]);
   }
   {
      const struct hk_sync_dep *src = &source->sync.req_vtx_indirect[HK_SYNC_CDM];
      struct hk_cs **cut = &packet->sync.req_vtx_indirect[HK_SYNC_CDM].cut;
      if (src->cut) {
         struct hk_cs *mapped = NULL;
         if (pre && src->cut == pre)
            mapped = packed_pre;
         else if (post && src->cut == post)
            mapped = packed_post;
         if (mapped)
            *cut = later_cdm_cut(*cut, mapped);
      }
      u_foreach_bit(kind, src->prior)
         *cut = later_cdm_cut(*cut, last[kind]);
      u_foreach_bit(kind, hk_sync_chain_kinds(src->prior))
         *cut = later_cdm_cut(*cut, left[kind]);
   }

   if (packed_pre) {
      u_foreach_bit(k, packed_pre->sync.kind)
         last[k] = later_cdm_cut(last[k], packed_pre);
   }
   if (packed_post) {
      u_foreach_bit(k, packed_post->sync.kind)
         last[k] = packed_post;
   }
}

static struct hk_cs *
find_slice_copy(const struct hk_cs *orig, const struct hk_cs *first_orig,
                const struct hk_cs *last_orig, struct hk_cs *cs_storage)
{
   if (!orig)
      return NULL;
   unsigned idx = 0;
   for (const struct list_head *pos = &first_orig->node;; pos = pos->next) {
      const struct hk_cs *cur = list_entry(pos, const struct hk_cs, node);
      if (cur == orig)
         return &cs_storage[idx];
      idx++;
      if (cur == last_orig)
         break;
   }
   return NULL;
}

bool
hk_render_pack_build_slice(struct hk_cmd_buffer *slice,
                           struct hk_cs *cs_storage,
                           const struct hk_cmd_buffer *source,
                           const struct hk_cs *first_orig,
                           const struct hk_cs *last_orig,
                           bool carry_tail_req, bool carry_in_slice_req,
                           const struct hk_cs *head_vdm,
                           const struct hk_cs *head_pre,
                           unsigned *count_out)
{
   if (!slice || !cs_storage || !source || !first_orig || !last_orig)
      return false;

   unsigned rec_count = 0;
   if (source->sync_pass_records.size) {
      if (!source->sync_pass_records.data)
         return false;
      util_dynarray_foreach(&source->sync_pass_records,
                            struct hk_sync_pass_record, rec) {
         if (find_slice_copy(rec->first, first_orig, last_orig, cs_storage) &&
             find_slice_copy(rec->last, first_orig, last_orig, cs_storage))
            rec_count++;
      }
   }

   const unsigned orig_rec_size = slice->sync_pass_records.size;
   util_dynarray_clear(&slice->sync_pass_records);
   struct hk_sync_pass_record *rec_dst = NULL;
   if (rec_count) {
      rec_dst = util_dynarray_grow(&slice->sync_pass_records,
                                   struct hk_sync_pass_record, rec_count);
      if (!rec_dst) {
         slice->sync_pass_records.size = orig_rec_size;
         return false;
      }
   }

   slice->vk.base.device = source->vk.base.device;
   slice->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   slice->usage_flags = 0;
   slice->submit_flags = 0;
   slice->pack_gen = 0;
   slice->has_rt_stack_replay = false;
   slice->has_stamp_redirects = false;
   slice->has_fused_copy = false;
   slice->uses_heap = false;
   slice->qcopy_record_gen = source->qcopy_record_gen;
   slice->qcopy_xfer_mem_barrier_gen = source->qcopy_xfer_mem_barrier_gen;
   slice->qcopy_xfer_exec_barrier_gen = source->qcopy_xfer_exec_barrier_gen;
   slice->qcopy_had_untracked_host_xfer = source->qcopy_had_untracked_host_xfer;
   slice->state.uses_events = source->state.uses_events;
   slice->cclear.dead_clears = NULL;
   if (!carry_tail_req && last_orig->node.next != &source->control_streams) {
      const struct hk_cs *next_cs =
         list_entry(last_orig->node.next, const struct hk_cs, node);
      const uint8_t n_exp = MIN2(next_cs->att_only_expose_mark,
                                 source->cclear.att_only_expose_count);
      slice->cclear.att_only_expose_count = n_exp;
      slice->cclear.att_only_expose_all_gen = next_cs->att_only_expose_gen;
      if (n_exp) {
         memcpy(slice->cclear.att_only_expose_ranges,
                source->cclear.att_only_expose_ranges,
                n_exp * sizeof(slice->cclear.att_only_expose_ranges[0]));
         memcpy(slice->cclear.att_only_expose_flags,
                source->cclear.att_only_expose_flags,
                n_exp * sizeof(slice->cclear.att_only_expose_flags[0]));
      }
      const uint8_t n_sync =
         MIN2(next_cs->sync_event_mark, source->cclear.sync_event_count);
      slice->cclear.sync_event_count = n_sync;
      slice->cclear.sync_event_overflow_gen = next_cs->sync_event_overflow_gen;
      if (n_sync) {
         memcpy(slice->cclear.sync_events, source->cclear.sync_events,
                n_sync * sizeof(slice->cclear.sync_events[0]));
      }
      slice->zclear.wrote_unknown_gen = next_cs->zclear_unknown_gen;
   } else {
      const uint8_t n_exp = source->cclear.att_only_expose_count;
      slice->cclear.att_only_expose_count = n_exp;
      slice->cclear.att_only_expose_all_gen =
         source->cclear.att_only_expose_all_gen;
      if (n_exp) {
         memcpy(slice->cclear.att_only_expose_ranges,
                source->cclear.att_only_expose_ranges,
                n_exp * sizeof(slice->cclear.att_only_expose_ranges[0]));
         memcpy(slice->cclear.att_only_expose_flags,
                source->cclear.att_only_expose_flags,
                n_exp * sizeof(slice->cclear.att_only_expose_flags[0]));
      }
      const uint8_t n_sync = source->cclear.sync_event_count;
      slice->cclear.sync_event_count = n_sync;
      slice->cclear.sync_event_overflow_gen =
         source->cclear.sync_event_overflow_gen;
      if (n_sync) {
         memcpy(slice->cclear.sync_events, source->cclear.sync_events,
                n_sync * sizeof(slice->cclear.sync_events[0]));
      }
      slice->zclear.wrote_unknown_gen = source->zclear.wrote_unknown_gen;
   }
   memset(&slice->sync, 0, sizeof(slice->sync));
   slice->sync.epoch = source->sync.epoch;
   slice->sync.has_alias_image_render = source->sync.has_alias_image_render;
   slice->sync.buffer_alias_mem_gen = source->sync.buffer_alias_mem_gen;
   slice->sync.used_alias_att_bloom = source->sync.used_alias_att_bloom;
   slice->sync.alias_att_bloom_gen = source->sync.alias_att_bloom_gen;
   slice->sync.alias_buf_img_gen = source->sync.alias_buf_img_gen;
   slice->sync.has_usc_inval_elided = source->sync.has_usc_inval_elided;
   slice->sync.buf_barrier_skipped_gfx_img =
      source->sync.buf_barrier_skipped_gfx_img;
   if (carry_tail_req || carry_in_slice_req)
      slice->sync.cdm_img_bloom = source->sync.cdm_img_bloom;
   list_inithead(&slice->control_streams);

   const struct hk_device *source_dev =
      source->vk.base.device ? hk_cmd_buffer_device(source) : NULL;
   const bool alias_mem_stale =
      source->sync.has_alias_image_render &&
      (!source_dev ||
       source->sync.buffer_alias_mem_gen !=
          p_atomic_read(&source_dev->buffer_alias_mem_gen));
   const bool alias_att_bloom_stale =
      source->sync.used_alias_att_bloom &&
      (!source_dev ||
       source->sync.alias_att_bloom_gen !=
          __atomic_load_n(&source_dev->image_va_alias_gen, __ATOMIC_ACQUIRE));

   unsigned count = 0;
   for (const struct list_head *pos = &first_orig->node;; pos = pos->next) {
      const struct hk_cs *orig = list_entry(pos, const struct hk_cs, node);
      struct hk_cs *dst = &cs_storage[count];
      *dst = *orig;
      list_inithead(&dst->node);
      dst->cmd = slice;
      dst->stream_owner = orig->stream_owner ? orig->stream_owner : orig->cmd;
      dst->sync.seq = count + 1;
      dst->sync.submit_slot = count;
      dst->sync.pre_seq = 0;
      if (dst->rt_stack_replay)
         slice->has_rt_stack_replay = true;
      if (dst->stamp_redirects.size)
         slice->has_stamp_redirects = true;
      if (dst->fused_copy)
         slice->has_fused_copy = true;
      if (dst->sync.heap_slot || dst->sync.packed_heap_slots)
         slice->uses_heap = true;

      dst->sync.prev_mem =
         find_slice_copy(orig->sync.prev_mem, first_orig, last_orig, cs_storage);
      dst->sync.frag_cdm_covered = find_slice_copy(
         orig->sync.frag_cdm_covered, first_orig, last_orig, cs_storage);
      dst->sync.ta_cdm_covered = find_slice_copy(
         orig->sync.ta_cdm_covered, first_orig, last_orig, cs_storage);
      dst->sync.frag_vdm_mem_covered = find_slice_copy(
         orig->sync.frag_vdm_mem_covered, first_orig, last_orig, cs_storage);
      dst->sync.usc_inval_anchor = find_slice_copy(
         orig->sync.usc_inval_anchor, first_orig, last_orig, cs_storage);
      if (orig->sync.vtx_dim_vdm_fallback) {
         struct hk_cs *mapped = find_slice_copy(
            orig->sync.vtx_dim_vdm_fallback, first_orig, last_orig, cs_storage);
         if (mapped) {
            dst->sync.vtx_dim_vdm_fallback = mapped;
         } else {
            dst->sync.vtx_dim_vdm_fallback = NULL;
            dst->sync.dep_ta_img_prior |=
               orig->sync.vtx_dim_vdm_fallback->sync.kind;
         }
      }
      if (orig->sync.att_barrier_fallback) {
         struct hk_cs *mapped = find_slice_copy(
            orig->sync.att_barrier_fallback, first_orig, last_orig, cs_storage);
         if (mapped) {
            dst->sync.att_barrier_fallback = mapped;
         } else {
            dst->sync.att_barrier_fallback = NULL;
            if (alias_mem_stale || alias_att_bloom_stale) {
               hk_sync_dep_merge_prior(
                  &dst->sync.dep[HK_SYNC_VDM],
                  orig->sync.att_barrier_fallback->sync.kind, UINT64_MAX);
               hk_sync_dep_merge_prior(
                  &dst->sync.dep_ta[HK_SYNC_VDM],
                  orig->sync.att_barrier_fallback->sync.kind, UINT64_MAX);
            }
         }
      }

      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         if (dst->sync.dep[sq].cut) {
            struct hk_cs *mapped = find_slice_copy(
               dst->sync.dep[sq].cut, first_orig, last_orig, cs_storage);
            if (mapped) {
               dst->sync.dep[sq].cut = mapped;
            } else {
               hk_sync_dep_merge_prior(&dst->sync.dep[sq],
                                       dst->sync.dep[sq].cut->sync.kind,
                                       UINT64_MAX);
               dst->sync.dep[sq].cut = NULL;
            }
         }
         if (dst->sync.dep_ta[sq].cut) {
            struct hk_cs *mapped = find_slice_copy(
               dst->sync.dep_ta[sq].cut, first_orig, last_orig, cs_storage);
            if (mapped) {
               dst->sync.dep_ta[sq].cut = mapped;
            } else {
               hk_sync_dep_merge_prior(&dst->sync.dep_ta[sq],
                                       dst->sync.dep_ta[sq].cut->sync.kind,
                                       UINT64_MAX);
               dst->sync.dep_ta[sq].cut = NULL;
            }
         }
         if (orig->sync.skip_fallback[sq]) {
            struct hk_cs *mapped = find_slice_copy(
               orig->sync.skip_fallback[sq], first_orig, last_orig, cs_storage);
            if (mapped) {
               dst->sync.skip_fallback[sq] = mapped;
            } else {
               dst->sync.skip_fallback[sq] = NULL;
               if (alias_att_bloom_stale) {
                  hk_sync_dep_merge_prior(&dst->sync.dep[sq],
                                          HK_SYNC_STREAM_KINDS, UINT64_MAX);
                  if (slice->sync.last_any[sq]) {
                     dst->sync.dep[sq].cut = hk_sync_later(
                        dst->sync.dep[sq].cut, slice->sync.last_any[sq]);
                  }
                  if (dst->sync.vtx_images) {
                     hk_sync_dep_merge_prior(&dst->sync.dep_ta[sq],
                                             HK_SYNC_STREAM_KINDS, UINT64_MAX);
                     if (slice->sync.last_any[sq]) {
                        dst->sync.dep_ta[sq].cut = hk_sync_later(
                           dst->sync.dep_ta[sq].cut, slice->sync.last_any[sq]);
                     }
                  }
               }
            }
         }
      }
      if (dst->sync.dep_cdm_vdm_ta.cut) {
         struct hk_cs *mapped = find_slice_copy(
            dst->sync.dep_cdm_vdm_ta.cut, first_orig, last_orig, cs_storage);
         if (mapped) {
            dst->sync.dep_cdm_vdm_ta.cut = mapped;
         } else {
            hk_sync_dep_merge_prior(&dst->sync.dep_cdm_vdm_ta,
                                    dst->sync.dep_cdm_vdm_ta.cut->sync.kind,
                                    UINT64_MAX);
            dst->sync.dep_cdm_vdm_ta.cut = NULL;
         }
      }
      if (dst->sync.cdm_ro_fallback.cut) {
         struct hk_cs *mapped = find_slice_copy(
            dst->sync.cdm_ro_fallback.cut, first_orig, last_orig, cs_storage);
         if (mapped) {
            dst->sync.cdm_ro_fallback.cut = mapped;
         } else {
            hk_sync_dep_merge_prior(&dst->sync.cdm_ro_fallback,
                                    dst->sync.cdm_ro_fallback.cut->sync.kind,
                                    UINT64_MAX);
            dst->sync.cdm_ro_fallback.cut = NULL;
         }
      }

      list_addtail(&dst->node, &slice->control_streams);
      const unsigned sq = hk_sync_sq(dst);
      u_foreach_bit(k, dst->sync.kind)
         slice->sync.last[k][sq] = dst;
      slice->sync.last_any[sq] = dst;
      count++;
      if (orig == last_orig)
         break;
   }

   for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         const struct hk_sync_dep *req = &source->sync.req[k][sq];
         if (carry_tail_req) {
            hk_sync_dep_merge_prior(&slice->sync.req[k][sq], req->prior,
                                    req->rpack_vdm_img_bloom);
            if (req->cut) {
               struct hk_cs *mapped =
                  find_slice_copy(req->cut, first_orig, last_orig, cs_storage);
               if (mapped)
                  slice->sync.req[k][sq].cut = mapped;
               else if (req->cut == head_vdm || req->cut == head_pre)
                  hk_sync_dep_merge_prior(&slice->sync.req[k][sq],
                                          req->cut->sync.kind, UINT64_MAX);
            }
         } else if (carry_in_slice_req && req->cut) {
            struct hk_cs *mapped =
               find_slice_copy(req->cut, first_orig, last_orig, cs_storage);
            if (mapped) {
               slice->sync.req[k][sq].cut = mapped;
            } else if (req->cut->sync.seq > last_orig->sync.seq ||
                       (req->cut->sync.seq == last_orig->sync.seq &&
                        req->cut->sync.pre_seq > last_orig->sync.pre_seq)) {
               /* A trailing barrier in `source` may have advanced req->cut to
                * the tail render (strictly after this prefix/middle slice)
                * while ordering earlier prefix work. Clamp to this slice's
                * latest stream on `sq` so the packed packet following the
                * slice still waits on the prefix slice; if a middle slice has
                * no stream on `sq`, fall back to the already-packed head. */
               if (slice->sync.last_any[sq]) {
                  slice->sync.req[k][sq].cut = slice->sync.last_any[sq];
               } else if (sq == HK_SYNC_VDM && head_vdm) {
                  hk_sync_dep_merge_prior(&slice->sync.req[k][sq],
                                          head_vdm->sync.kind, UINT64_MAX);
               } else if (sq == HK_SYNC_CDM && head_pre) {
                  hk_sync_dep_merge_prior(&slice->sync.req[k][sq],
                                          head_pre->sync.kind, UINT64_MAX);
               }
            } else if (req->cut == head_vdm || req->cut == head_pre) {
               hk_sync_dep_merge_prior(&slice->sync.req[k][sq],
                                       req->cut->sync.kind, UINT64_MAX);
            }
         }
      }
   }

   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      const struct hk_sync_dep *req = &source->sync.req_vtx_indirect[sq];
      if (carry_tail_req) {
         hk_sync_dep_merge_prior(&slice->sync.req_vtx_indirect[sq], req->prior,
                                 req->rpack_vdm_img_bloom);
         if (req->cut) {
            struct hk_cs *mapped =
               find_slice_copy(req->cut, first_orig, last_orig, cs_storage);
            if (mapped)
               slice->sync.req_vtx_indirect[sq].cut = mapped;
            else if (req->cut == head_vdm || req->cut == head_pre)
               hk_sync_dep_merge_prior(&slice->sync.req_vtx_indirect[sq],
                                       req->cut->sync.kind, UINT64_MAX);
         }
      } else if (carry_in_slice_req && req->cut) {
         struct hk_cs *mapped =
            find_slice_copy(req->cut, first_orig, last_orig, cs_storage);
         if (mapped) {
            slice->sync.req_vtx_indirect[sq].cut = mapped;
         } else if (req->cut->sync.seq > last_orig->sync.seq ||
                    (req->cut->sync.seq == last_orig->sync.seq &&
                     req->cut->sync.pre_seq > last_orig->sync.pre_seq)) {
            if (slice->sync.last_any[sq]) {
               slice->sync.req_vtx_indirect[sq].cut = slice->sync.last_any[sq];
            } else if (sq == HK_SYNC_VDM && head_vdm) {
               hk_sync_dep_merge_prior(&slice->sync.req_vtx_indirect[sq],
                                       head_vdm->sync.kind, UINT64_MAX);
            } else if (sq == HK_SYNC_CDM && head_pre) {
               hk_sync_dep_merge_prior(&slice->sync.req_vtx_indirect[sq],
                                       head_pre->sync.kind, UINT64_MAX);
            }
         } else if (req->cut == head_vdm || req->cut == head_pre) {
            hk_sync_dep_merge_prior(&slice->sync.req_vtx_indirect[sq],
                                    req->cut->sync.kind, UINT64_MAX);
         }
      }
   }

   {
      const struct hk_sync_dep *req = &source->sync.req_cdm_vdm_ta;
      if (carry_tail_req) {
         hk_sync_dep_merge_prior(&slice->sync.req_cdm_vdm_ta, req->prior,
                                 req->rpack_vdm_img_bloom);
         if (req->cut) {
            struct hk_cs *mapped =
               find_slice_copy(req->cut, first_orig, last_orig, cs_storage);
            if (mapped)
               slice->sync.req_cdm_vdm_ta.cut = mapped;
            else if (req->cut == head_vdm || req->cut == head_pre)
               hk_sync_dep_merge_prior(&slice->sync.req_cdm_vdm_ta,
                                       req->cut->sync.kind, UINT64_MAX);
         }
      } else if (carry_in_slice_req && req->cut) {
         struct hk_cs *mapped =
            find_slice_copy(req->cut, first_orig, last_orig, cs_storage);
         if (mapped) {
            slice->sync.req_cdm_vdm_ta.cut = mapped;
         } else if (req->cut->sync.seq > last_orig->sync.seq ||
                    (req->cut->sync.seq == last_orig->sync.seq &&
                     req->cut->sync.pre_seq > last_orig->sync.pre_seq)) {
            if (slice->sync.last_any[HK_SYNC_VDM]) {
               slice->sync.req_cdm_vdm_ta.cut =
                  slice->sync.last_any[HK_SYNC_VDM];
            } else if (head_vdm) {
               hk_sync_dep_merge_prior(&slice->sync.req_cdm_vdm_ta,
                                       head_vdm->sync.kind, UINT64_MAX);
            }
         } else if (req->cut == head_vdm || req->cut == head_pre) {
            hk_sync_dep_merge_prior(&slice->sync.req_cdm_vdm_ta,
                                    req->cut->sync.kind, UINT64_MAX);
         }
      }
   }

   if (rec_dst) {
      unsigned rec_idx = 0;
      util_dynarray_foreach(&source->sync_pass_records,
                            struct hk_sync_pass_record, rec) {
         struct hk_cs *first_copy =
            find_slice_copy(rec->first, first_orig, last_orig, cs_storage);
         struct hk_cs *last_copy =
            find_slice_copy(rec->last, first_orig, last_orig, cs_storage);
         if (!first_copy || !last_copy)
            continue;
         rec_dst[rec_idx++] = (struct hk_sync_pass_record){
            .fp = rec->fp,
            .first = first_copy,
            .last = last_copy,
            .tile_bloom = rec->tile_bloom,
         };
      }
      assert(rec_idx == rec_count);
   }

   if (count_out)
      *count_out = count;
   return true;
}

void
hk_render_pack_bind_post_cuts(struct hk_cs *post, struct hk_cs *render,
                              struct hk_cs *pre_cs, unsigned n_pre)
{
   post->sync.dep[HK_SYNC_VDM].cut = render;
   post->sync.dep_ta[HK_SYNC_VDM].cut = render;
   if (n_pre) {
      post->sync.dep[HK_SYNC_CDM].cut = &pre_cs[n_pre - 1];
      post->sync.dep_ta[HK_SYNC_CDM].cut = &pre_cs[n_pre - 1];
   }
}

void
hk_render_pack_finish(struct hk_cmd_buffer *packet, struct hk_cs *cs)
{
   if (!packet || !cs)
      return;
   u_foreach_bit(k, cs->sync.kind)
      packet->sync.last[k][HK_SYNC_VDM] = cs;
   packet->sync.last_any[HK_SYNC_VDM] = cs;
}

bool
hk_image_va_unknown_or_external(const struct hk_image *image)
{
   if (!image || image->ax03 || image->plane_count == 0 ||
       image->plane_count > ARRAY_SIZE(image->planes))
      return true;
   if (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT)
      return true;
   for (unsigned p = 0; p < image->plane_count; ++p) {
      const struct hk_image_plane *plane = &image->planes[p];
      const struct hk_device_memory *mem = plane->mem;
      if (!mem || mem->alias_import || mem->alias_fd ||
          mem->vk.export_handle_types != 0)
         return true;
      if (!plane->addr || !plane->layout.size_B)
         return true;
      if (plane->addr + plane->layout.size_B < plane->addr)
         return true;
   }
   return false;
}

static void
hk_render_pack_va_ranges_insert(struct util_dynarray *ranges, bool *overflow,
                                uint64_t lo, uint64_t hi)
{
   struct hk_render_pack_va_range *r = ranges->data;
   const unsigned n =
      util_dynarray_num_elements(ranges, struct hk_render_pack_va_range);

   /* First index whose interval ends at or after `lo` (touching or overlapping). */
   unsigned l = 0, h = n;
   while (l < h) {
      const unsigned m = l + (h - l) / 2;
      if (r[m].hi < lo)
         l = m + 1;
      else
         h = m;
   }
   const unsigned first = l;

   /* Coalesce every interval that overlaps or touches `[lo, hi)`. Merging
    * adjacent intervals `[a, b)` and `[b, c)` into `[a, c)` is exact for all
    * non-empty query intervals `[qlo, qhi)`. */
   unsigned last = first;
   while (last < n && r[last].lo <= hi) {
      lo = MIN2(lo, r[last].lo);
      hi = MAX2(hi, r[last].hi);
      last++;
   }

   const unsigned merged = last - first;
   if (merged == 0) {
      if (!util_dynarray_grow(ranges, struct hk_render_pack_va_range, 1)) {
         *overflow = true;
         return;
      }
      r = ranges->data;
      if (first < n)
         memmove(&r[first + 1], &r[first], (n - first) * sizeof(*r));
      r[first] = (struct hk_render_pack_va_range){.lo = lo, .hi = hi};
   } else {
      r[first] = (struct hk_render_pack_va_range){.lo = lo, .hi = hi};
      if (merged > 1) {
         if (last < n)
            memmove(&r[first + 1], &r[last], (n - last) * sizeof(*r));
         ranges->size -= (merged - 1) * sizeof(*r);
      }
   }
}

void
hk_render_pack_note_undef_alias_image(struct util_dynarray *ranges,
                                      bool *overflow,
                                      const struct vk_image *image)
{
   if (!ranges || !overflow || *overflow)
      return;
   if (!image) {
      *overflow = true;
      return;
   }

   const struct hk_image *img = container_of(image, struct hk_image, vk);
   if (hk_image_va_unknown_or_external(img)) {
      *overflow = true;
      return;
   }

   for (unsigned p = 0; p < img->plane_count && !*overflow; ++p) {
      const uint64_t lo = img->planes[p].addr;
      const uint64_t hi = lo + img->planes[p].layout.size_B;
      hk_render_pack_va_ranges_insert(ranges, overflow, lo, hi);
   }
}

#define HK_RENDER_PACK_MAX_UNDEF_ALIAS_IMAGES 512u

void
hk_render_pack_note_undef_alias_image_ptr(struct util_dynarray *images,
                                          bool *overflow,
                                          const struct vk_image *image)
{
   if (!images || !overflow || *overflow)
      return;
   if (!image) {
      *overflow = true;
      return;
   }

   const unsigned n =
      util_dynarray_num_elements(images, const struct vk_image *);
   const struct vk_image **arr = images->data;
   const uintptr_t key = (uintptr_t)image;
   unsigned l = 0, h = n;
   while (l < h) {
      const unsigned m = l + (h - l) / 2;
      if ((uintptr_t)arr[m] < key)
         l = m + 1;
      else
         h = m;
   }
   if (l < n && arr[l] == image)
      return;
   if (n >= HK_RENDER_PACK_MAX_UNDEF_ALIAS_IMAGES) {
      *overflow = true;
      return;
   }
   if (!util_dynarray_grow(images, const struct vk_image *, 1)) {
      *overflow = true;
      return;
   }
   arr = images->data;
   if (l < n)
      memmove(&arr[l + 1], &arr[l], (n - l) * sizeof(*arr));
   arr[l] = image;
}

static bool
hk_image_overlaps_va_ranges(const struct vk_image *vk_img,
                            const struct hk_render_pack_va_range *r, unsigned n)
{
   const struct hk_image *img = container_of(vk_img, struct hk_image, vk);
   if (hk_image_va_unknown_or_external(img))
      return true;

   for (unsigned p = 0; p < img->plane_count; ++p) {
      const uint64_t alo = img->planes[p].addr;
      const uint64_t ahi = alo + img->planes[p].layout.size_B;
      unsigned l = 0, h = n;
      while (l < h) {
         const unsigned m = l + (h - l) / 2;
         if (r[m].hi <= alo)
            l = m + 1;
         else
            h = m;
      }
      if (l < n && r[l].lo < ahi)
         return true;
   }
   return false;
}

bool
hk_render_pack_pass_aliases_va_ranges_ex(
   const struct hk_render_pack_pass *pass, const struct util_dynarray *ranges,
   const struct util_dynarray *undef_images, bool overflow,
   bool images_overflow)
{
   if (!pass || overflow || !ranges)
      return true;

   const unsigned n =
      util_dynarray_num_elements(ranges, struct hk_render_pack_va_range);
   if (n == 0)
      return false;

   /* Resuming dynamic rendering ignores loadOp and continues the suspended
    * pass's tile contents, so every attachment must stay strictly disjoint
    * from UNDEFINED ALIAS_BIT transitions. */
   const bool allow_self_undef =
      !(pass->flags & VK_RENDERING_RESUMING_BIT) && undef_images &&
      !images_overflow;
   const unsigned n_imgs =
      allow_self_undef
         ? util_dynarray_num_elements(undef_images, const struct vk_image *)
         : 0;
   const struct vk_image *const *imgs = allow_self_undef ? undef_images->data
                                                         : NULL;
   const struct hk_render_pack_va_range *r = ranges->data;

   for (unsigned s = 0; s < HK_RENDER_PACK_SLOTS; ++s) {
      if (pass->att[s].resolve_image &&
          hk_image_overlaps_va_ranges(pass->att[s].resolve_image, r, n))
         return true;
      const struct vk_image *att_vk = pass->att[s].image;
      if (!att_vk || !hk_image_overlaps_va_ranges(att_vk, r, n))
         continue;

      /* Only a whole-attachment CLEAR or DONT_CARE slot (strictly excluding
       * LOAD_OP_LOAD and LOAD_OP_NONE) may tolerate an UNDEFINED transition,
       * and ONLY when every overlapping transitioned ALIAS_BIT image is that
       * exact attachment image itself (zero overlapping foreign aliases). */
      const bool slot_overwrites =
         allow_self_undef && pass->att[s].whole_attachment &&
         (pass->att[s].load_op == VK_ATTACHMENT_LOAD_OP_CLEAR ||
          pass->att[s].load_op == VK_ATTACHMENT_LOAD_OP_DONT_CARE);
      if (!slot_overwrites)
         return true;

      const struct hk_image *att_img = container_of(att_vk, struct hk_image, vk);
      if (hk_image_va_unknown_or_external(att_img))
         return true;

      bool found_self = false;
      for (unsigned i = 0; i < n_imgs; ++i) {
         const struct vk_image *t = imgs[i];
         if (!t)
            return true;
         if (t == att_vk) {
            found_self = true;
            continue;
         }
         if (hk_images_va_overlap_exact(att_img,
                                        container_of(t, struct hk_image, vk)))
            return true;
      }
      if (!found_self)
         return true;
   }
   return false;
}

bool
hk_render_pack_pass_aliases_va_ranges(const struct hk_render_pack_pass *pass,
                                      const struct util_dynarray *ranges,
                                      bool overflow)
{
   return hk_render_pack_pass_aliases_va_ranges_ex(pass, ranges, NULL, overflow,
                                                   true);
}

bool
hk_images_va_overlap_exact(const struct hk_image *a, const struct hk_image *b)
{
   if (!a || !b || a == b)
      return true;
   if (hk_image_va_unknown_or_external(a) || hk_image_va_unknown_or_external(b))
      return true;

   for (unsigned pa = 0; pa < a->plane_count; ++pa) {
      const uint64_t alo = a->planes[pa].addr;
      const uint64_t ahi = alo + a->planes[pa].layout.size_B;
      for (unsigned pb = 0; pb < b->plane_count; ++pb) {
         const uint64_t blo = b->planes[pb].addr;
         const uint64_t bhi = blo + b->planes[pb].layout.size_B;
         if (alo < bhi && blo < ahi)
            return true;
      }
   }
   return false;
}

bool
hk_render_pack_pass_aliases_image(const struct hk_render_pack_pass *pass,
                                  const struct vk_image *image)
{
   if (!pass || !image)
      return true;

   const struct hk_image *img = container_of(image, struct hk_image, vk);
   for (unsigned s = 0; s < HK_RENDER_PACK_SLOTS; ++s) {
      if (pass->att[s].image &&
          hk_images_va_overlap_exact(
             container_of(pass->att[s].image, struct hk_image, vk), img))
         return true;
      if (pass->att[s].resolve_image &&
          hk_images_va_overlap_exact(
             container_of(pass->att[s].resolve_image, struct hk_image, vk), img))
         return true;
   }
   return false;
}

static bool
rpack_pre_cs_chip_boundary(const struct hk_device *dev,
                           bool *visible_completion_out)
{
   if (!dev || !agx_chip_agx3_path(dev->dev.chip))
      return false;

   if (agx_chip_g17_m5(dev->dev.chip)) {
      if (!(dev->dev.params.features &
            DRM_ASAHI_FEATURE_COMPUTE_VISIBLE_COMPLETION))
         return false;
      if (visible_completion_out)
         *visible_completion_out = true;
      return true;
   }

   if (agx_chip_is_agx3d(dev->dev.chip) && hk_cdm_visible_completion(dev)) {
      if (visible_completion_out)
         *visible_completion_out = true;
      return true;
   }

   if (visible_completion_out)
      *visible_completion_out = false;
   return true;
}

static bool
rpack_pre_cs_copy_eligible(const struct hk_cs *cs, bool alias_scope)
{
   if (!cs->alias_sites)
      return true;

   const struct hk_cmd_buffer *owner = cs->stream_owner ?: cs->cmd;
   return alias_scope && owner && p_atomic_read(&owner->alias_patched);
}

static bool
rpack_pre_cs_elide_intermediate_barrier(const struct hk_device *dev,
                                        const struct hk_cs *pre_cs,
                                        unsigned first, unsigned idx,
                                        size_t body_len)
{
   const struct hk_cs *cur = &pre_cs[idx];
   const struct hk_cs *next = &pre_cs[idx + 1];
   const bool next_cut_in_group =
      (next->sync.dep[HK_SYNC_CDM].cut >= &pre_cs[first] &&
       next->sync.dep[HK_SYNC_CDM].cut <= cur) ||
      (next->sync.dep_ta[HK_SYNC_CDM].cut >= &pre_cs[first] &&
       next->sync.dep_ta[HK_SYNC_CDM].cut <= cur);
   return agx_chip_elide_app_dispatch_barrier(dev->dev.chip) &&
          cur->sync.heap_slot == 0 && !cur->leading_barrier_end &&
          !next->leading_barrier_end && !next_cut_in_group &&
          body_len > AGX3_CDM_BARRIER_SIZE;
}

bool
hk_render_pack_pre_cs_coalesce_eligible(const struct hk_device *dev,
                                        const struct hk_cs *cs,
                                        const uint8_t *terminate,
                                        size_t terminate_size,
                                        bool alias_scope)
{
   if (!cs || !terminate ||
       terminate_size != AGX3_CDM_STREAM_TERMINATE_SIZE)
      return false;

   bool visible_completion = false;
   if (!rpack_pre_cs_chip_boundary(dev, &visible_completion))
      return false;

   if (cs->type != HK_CS_CDM || !cs->robust_index_only ||
       cs->stats.cmds == 0 || cs->stats.calls != 0 || cs->stream_linked ||
       cs->calls_stream || cs->sib_indirect || cs->m5_native_rq ||
       cs->gen1_native_rq || cs->as_build || cs->query_access ||
       cs->query_access_untracked || cs->query_access_ranges.size ||
       cs->imm_writes.size || cs->imm_write_query_untracked ||
       cs->imm_write_query_ranges.size || cs->pending_indirect.size ||
       (agx_chip_indirect_geometry_flush(dev->dev.chip) && cs->has_indirect_groups) ||
       cs->query_reset_pending || cs->timestamp.start.handle ||
       cs->timestamp.end.handle || cs->g17p_timestamp_query ||
       cs->g18_dispatch_sealed || cs->cdm_barrier_split ||
       cs->drain_render_stores_after || cs->reads_ro_shadow ||
       cs->g17p_storage_no_merge || cs->rt_global_stack_bo ||
       cs->rt_stack_replay || cs->sparse_sites || cs->lazy_twin_sites ||
       cs->sync.brl_transition || cs->uses_global_atomics ||
       !rpack_pre_cs_copy_eligible(cs, alias_scope))
      return false;

   const uint8_t *start = (const uint8_t *)cs->start;
   const uint8_t *cur = (const uint8_t *)cs->current;
   if (!start || !cur || cur <= start + terminate_size)
      return false;

   const uint8_t *end = cur - terminate_size;
   if (memcmp(end, terminate, terminate_size) != 0)
      return false;
   if ((size_t)(end - start) <= AGX3_CDM_BARRIER_SIZE)
      return false;

   if (cs->strong_flush_end != end)
      return false;
   if (visible_completion && hk_cdm_memory_scope_form(dev) &&
       cs->memory_flush_end != end)
      return false;

   return true;
}

static bool
rpack_pre_cs_resources_compatible(const struct hk_cs *a, const struct hk_cs *b)
{
   if (!a->compute_resources.size || !b->compute_resources.size)
      return true;
   return a->compute_resources.size == b->compute_resources.size &&
          a->compute_resources.data && b->compute_resources.data &&
          memcmp(a->compute_resources.data, b->compute_resources.data,
                 a->compute_resources.size) == 0;
}

size_t
hk_render_pack_pre_cs_plan(const struct hk_device *dev,
                           const struct hk_cs *pre_cs, unsigned n_pre,
                           const uint8_t *terminate, size_t terminate_size,
                           bool alias_scope, size_t base_offset,
                           struct hk_rpack_pre_group *groups,
                           unsigned *group_count_out)
{
   if (group_count_out)
      *group_count_out = 0;
   if (!dev || !pre_cs || n_pre < 2)
      return 0;

   const uint32_t m5_window = hk_m5_rt_window_threads(&dev->m5_rt);
   const bool g18_res = agx_g18_compute_resources(&dev->dev);
   const uint32_t att_limit = hk_compute_attachment_limit(dev);
   const size_t lead = dev->cdm_host_write_flush ? HK_HOST_WRITE_FLUSH_SIZE : 0;
   size_t total = 0;
   unsigned ng = 0;

   for (unsigned i = 0; i < n_pre;) {
      if (!hk_render_pack_pre_cs_coalesce_eligible(dev, &pre_cs[i], terminate,
                                                   terminate_size,
                                                   alias_scope) ||
          (att_limit &&
           !hk_drm_attachment_set_can_add(&pre_cs[i].compute_attachments, NULL,
                                          0, att_limit))) {
         ++i;
         continue;
      }

      const struct hk_cs *res_ref =
         pre_cs[i].compute_resources.size ? &pre_cs[i] : NULL;
      struct hk_drm_attachment_set group_atts = {0};
      if (att_limit)
         hk_drm_attachment_set_copy(&group_atts, &pre_cs[i].compute_attachments);
      uint32_t max_wg = pre_cs[i].m5_max_workgroup_threads;
      uint32_t group_cmds = pre_cs[i].stats.cmds;
      unsigned j = i + 1;
      while (j < n_pre &&
             hk_render_pack_pre_cs_coalesce_eligible(dev, &pre_cs[j], terminate,
                                                     terminate_size,
                                                     alias_scope) &&
             pre_cs[j].sync.heap_slot == pre_cs[i].sync.heap_slot &&
             (!res_ref || rpack_pre_cs_resources_compatible(res_ref, &pre_cs[j]))) {
         if (g18_res && group_cmds + pre_cs[j].stats.cmds > HK_AGX3D_BATCH_LAUNCHES)
            break;
         const uint32_t next_wg =
            MAX2(max_wg, pre_cs[j].m5_max_workgroup_threads);
         if (agx_chip_g17_m5(dev->dev.chip) &&
             !hk_m5_rt_window_holds(m5_window, false, next_wg))
            break;
         if (att_limit &&
             !hk_drm_attachment_set_can_add(&group_atts,
                                            pre_cs[j].compute_attachments.list,
                                            pre_cs[j].compute_attachments.count,
                                            att_limit))
            break;
         if (!res_ref && pre_cs[j].compute_resources.size)
            res_ref = &pre_cs[j];
         if (att_limit) {
            for (unsigned a = 0; a < pre_cs[j].compute_attachments.count; ++a) {
               const struct drm_asahi_attachment *att =
                  &pre_cs[j].compute_attachments.list[a];
               if (!att->pointer || !att->size)
                  continue;
               hk_drm_attachment_set_add(&group_atts, att->pointer, att->size);
            }
            group_atts.complete &= pre_cs[j].compute_attachments.complete;
         }
         max_wg = next_wg;
         group_cmds += pre_cs[j].stats.cmds;
         ++j;
      }

      const unsigned count = j - i;
      if (count >= 2) {
         size_t written = 0;
         for (unsigned m = 0; m < count; ++m) {
            const struct hk_cs *s = &pre_cs[i + m];
            const size_t body =
               (size_t)((const uint8_t *)s->current - (const uint8_t *)s->start) -
               terminate_size;
            const bool elide_bar =
               m + 1 < count &&
               rpack_pre_cs_elide_intermediate_barrier(dev, pre_cs, i, i + m,
                                                       body);
            written += elide_bar ? (body - AGX3_CDM_BARRIER_SIZE) : body;
         }
         written += terminate_size;
         const size_t span =
            ALIGN_POT(lead + written + HK_CS_SPACE_PADDING, 64u);
         if (groups) {
            groups[ng] = (struct hk_rpack_pre_group){
               .first = i,
               .count = count,
               .offset = base_offset + total + lead,
               .bytes = written,
            };
         }
         total += span;
         ng++;
      }

      i = j;
   }

   if (group_count_out)
      *group_count_out = ng;
   return total;
}

static void
rpack_merge_precomp_anatomy(struct hk_cs *a, const struct hk_cs *b)
{
   for (unsigned j = 0; j < HK_FA_FS_MAX && b->anatomy_precomp[j].dispatches;
        ++j) {
      unsigned i = 0;
      while (i < HK_FA_FS_MAX && a->anatomy_precomp[i].dispatches &&
             a->anatomy_precomp[i].program != b->anatomy_precomp[j].program)
         ++i;
      if (i == HK_FA_FS_MAX) {
         a->anatomy_precomp_other += b->anatomy_precomp[j].dispatches;
         continue;
      }
      const uint64_t t = b->anatomy_precomp[j].threads;
      a->anatomy_precomp[i].threads =
         a->anatomy_precomp[i].dispatches == 0 ? t
         : (t == UINT64_MAX || a->anatomy_precomp[i].threads == UINT64_MAX)
            ? UINT64_MAX
            : a->anatomy_precomp[i].threads + t;
      a->anatomy_precomp[i].program = b->anatomy_precomp[j].program;
      a->anatomy_precomp[i].dispatches += b->anatomy_precomp[j].dispatches;
   }
   a->anatomy_precomp_other += b->anatomy_precomp_other;
}

static struct hk_cs *
rpack_remap_pre_ptr(struct hk_cs *ptr, struct hk_cs *pre_cs, unsigned n_pre,
                    const unsigned *pre_map)
{
   if (ptr >= pre_cs && ptr < pre_cs + n_pre)
      return &pre_cs[pre_map[ptr - pre_cs]];
   return ptr;
}

unsigned
hk_render_pack_pre_cs_coalesce(
   const struct hk_device *dev, struct hk_cmd_buffer *pkt_cmd,
   struct hk_cs *render_cs, struct hk_cs *pre_cs, unsigned n_pre,
   struct hk_cs *post_cs, unsigned n_post,
   const struct hk_rpack_pre_group *groups, unsigned group_count,
   uint8_t *buf_cpu, uint64_t buf_gpu, const uint8_t *terminate,
   size_t terminate_size)
{
   if (!dev || !pre_cs || !groups || !group_count || !buf_cpu || !terminate)
      return n_pre;

   bool visible_completion = false;
   if (!rpack_pre_cs_chip_boundary(dev, &visible_completion))
      return n_pre;

   assert(n_pre <= 16);
   unsigned pre_map[16];
   memset(pre_map, 0, sizeof(pre_map));

   /* Detach all original hoisted pre_cs nodes before compacting pre_cs[] in
    * place so linked-list links stay valid. */
   const bool relink_list = pkt_cmd && !list_is_empty(&pkt_cmd->control_streams);
   if (relink_list) {
      for (unsigned i = 0; i < n_pre; ++i)
         list_del(&pre_cs[i].node);
   }

   unsigned new_n = 0;
   unsigned g_idx = 0;
   for (unsigned i = 0; i < n_pre;) {
      if (g_idx < group_count && groups[g_idx].first == i) {
         const struct hk_rpack_pre_group *g = &groups[g_idx++];
         uint8_t *dst_buf = buf_cpu + g->offset;
         uint8_t *p = dst_buf;
         if (dev->cdm_host_write_flush)
            agx3_cmdstream_store_le32(dst_buf - HK_HOST_WRITE_FLUSH_SIZE,
                                      dev->cdm_host_write_flush);
         for (unsigned m = 0; m < g->count; ++m) {
            const struct hk_cs *s = &pre_cs[i + m];
            const size_t body =
               (size_t)((const uint8_t *)s->current - (const uint8_t *)s->start) -
               terminate_size;
            const bool elide_bar =
               m + 1 < g->count &&
               rpack_pre_cs_elide_intermediate_barrier(dev, pre_cs, i, i + m,
                                                       body);
            const size_t copy_len =
               elide_bar ? (body - AGX3_CDM_BARRIER_SIZE) : body;
            memcpy(p, s->start, copy_len);
            p += copy_len;
         }
         memcpy(p, terminate, terminate_size);
         p += terminate_size;
         assert((size_t)(p - dst_buf) == g->bytes);
         memset(p, 0, HK_CS_SPACE_PADDING);

         struct hk_cs merged = pre_cs[i];
         merged.node = (struct list_head){0};
         merged.addr = buf_gpu + g->offset;
         merged.start = dst_buf;
         merged.host_write_flush = dev->cdm_host_write_flush != 0;
         merged.current = p;
         merged.end = p + HK_CS_SPACE_PADDING;
         merged.stream_owner = NULL;
         merged.strong_flush_end = p - terminate_size;
         merged.weak_barrier_end = NULL;
         merged.memory_flush_end =
            (visible_completion && hk_cdm_memory_scope_form(dev))
               ? merged.strong_flush_end : NULL;
         merged.ends_with_memory_flush = merged.memory_flush_end != NULL;
         merged.visible_completion = visible_completion;
         merged.overlap_precomp_end = NULL;
         merged.app_dispatch_end = NULL;
         merged.pending_att_flush = false;
         merged.leading_barrier_end =
            merged.leading_barrier_end ? dst_buf + AGX3_CDM_BARRIER_SIZE : NULL;
         merged.alias_sites = 0;
         merged.alias_pin = NULL;
         merged.sparse_sites = 0;
         merged.lazy_twin_sites = 0;

         int max_cut_old = -1;
         int max_cut_ta_old = -1;
         for (unsigned m = 0; m < g->count; ++m) {
            const struct hk_cs *s = &pre_cs[i + m];
            struct hk_cs *c = s->sync.dep[HK_SYNC_CDM].cut;
            if (c >= pre_cs && c < pre_cs + i)
               max_cut_old = MAX2(max_cut_old, (int)(c - pre_cs));
            struct hk_cs *ct = s->sync.dep_ta[HK_SYNC_CDM].cut;
            if (ct >= pre_cs && ct < pre_cs + i)
               max_cut_ta_old = MAX2(max_cut_ta_old, (int)(ct - pre_cs));
            if (m == 0)
               continue;

            merged.stats.cmds += s->stats.cmds;
            merged.stats.flushes += s->stats.flushes;
            merged.anatomy_strong_tails += s->anatomy_strong_tails;
            merged.scratch.cs.main |= s->scratch.cs.main;
            merged.scratch.cs.preamble |= s->scratch.cs.preamble;
            merged.uses_sampler_heap |= s->uses_sampler_heap;
            merged.m5_matrix_ops |= s->m5_matrix_ops;
            merged.pre_gfx_writes_preamble |= s->pre_gfx_writes_preamble;
            merged.pre_gfx_needs_end_flush |= s->pre_gfx_needs_end_flush;
            const unsigned att_count =
               MIN2(s->compute_attachments.count,
                    HK_DRM_MAX_FRAGMENT_ATTACHMENTS);
            if (s->compute_attachments.count > HK_DRM_MAX_FRAGMENT_ATTACHMENTS) {
               merged.compute_attachments.complete = false;
               merged.dead_clear_cdm_unknown = true;
            }
            for (unsigned a = 0; a < att_count; ++a) {
               const struct drm_asahi_attachment *att =
                  &s->compute_attachments.list[a];
               if (!att->pointer || !att->size)
                  continue;
               if (!hk_drm_attachment_set_add(&merged.compute_attachments,
                                              att->pointer, att->size)) {
                  merged.compute_attachments.complete = false;
                  merged.dead_clear_cdm_unknown = true;
               }
            }
            merged.compute_attachments.complete &=
               s->compute_attachments.complete;
            merged.dead_clear_cdm_unknown |=
               s->dead_clear_cdm_unknown || s->compute_attachments.overflowed;
            merged.m5_max_workgroup_threads =
               MAX2(merged.m5_max_workgroup_threads,
                    s->m5_max_workgroup_threads);
            hk_g18_merge_compute_resources(&merged.g18_compute_resources,
                                           &s->g18_compute_resources);
            if (!merged.compute_resources.size && s->compute_resources.size)
               merged.compute_resources = s->compute_resources;
            rpack_merge_precomp_anatomy(&merged, s);

            merged.sync.kind |= s->sync.kind;
            merged.sync.depth_only_pre_gfx &= s->sync.depth_only_pre_gfx;
            merged.sync.robust_index_pre_gfx &= s->sync.robust_index_pre_gfx;
            merged.sync.indirect_vdm_pre_gfx &= s->sync.indirect_vdm_pre_gfx;
            merged.sync.pre_gfx_no_img_sync &= s->sync.pre_gfx_no_img_sync;
            merged.sync.vtx_images |= s->sync.vtx_images;
            merged.sync.vtx_exec |= s->sync.vtx_exec;
            merged.sync.vtx_mem |= s->sync.vtx_mem;
            merged.sync.vtx_vb |= s->sync.vtx_vb;
            merged.sync.vtx_ubo |= s->sync.vtx_ubo;
            merged.sync.vtx_indirect |= s->sync.vtx_indirect;
            merged.sync.reads_images |= s->sync.reads_images;
            merged.sync.writes_images |= s->sync.writes_images;
            merged.sync.xfer_img_bloom |= s->sync.xfer_img_bloom;
            merged.sync.cdm_access_uab_poisoned = true;
            for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
               hk_sync_dep_merge_prior(&merged.sync.dep[sq],
                                       s->sync.dep[sq].prior,
                                       s->sync.dep[sq].rpack_vdm_img_bloom);
               hk_sync_dep_merge_prior(&merged.sync.dep_ta[sq],
                                       s->sync.dep_ta[sq].prior,
                                       s->sync.dep_ta[sq].rpack_vdm_img_bloom);
            }
            hk_sync_dep_merge_prior(&merged.sync.dep_cdm_vdm_ta,
                                    s->sync.dep_cdm_vdm_ta.prior,
                                    s->sync.dep_cdm_vdm_ta.rpack_vdm_img_bloom);
         }
         merged.sync.dep[HK_SYNC_CDM].cut =
            max_cut_old >= 0 ? &pre_cs[pre_map[max_cut_old]] : NULL;
         merged.sync.dep_ta[HK_SYNC_CDM].cut =
            max_cut_ta_old >= 0 ? &pre_cs[pre_map[max_cut_ta_old]] : NULL;
         if (agx_g18_compute_resources(&dev->dev) &&
             merged.stats.cmds >= HK_AGX3D_BATCH_LAUNCHES)
            merged.g18_dispatch_sealed = true;

         pre_cs[new_n] = merged;
         for (unsigned m = 0; m < g->count; ++m)
            pre_map[i + m] = new_n;
         new_n++;
         i += g->count;
      } else {
         struct hk_cs cur = pre_cs[i];
         cur.node = (struct list_head){0};
         cur.sync.dep[HK_SYNC_CDM].cut =
            rpack_remap_pre_ptr(cur.sync.dep[HK_SYNC_CDM].cut, pre_cs, i,
                                pre_map);
         cur.sync.dep_ta[HK_SYNC_CDM].cut =
            rpack_remap_pre_ptr(cur.sync.dep_ta[HK_SYNC_CDM].cut, pre_cs, i,
                                pre_map);
         pre_cs[new_n] = cur;
         pre_map[i] = new_n;
         new_n++;
         i++;
      }
   }

   if (relink_list) {
      for (unsigned j = new_n; j-- > 0;)
         list_add(&pre_cs[j].node, &pkt_cmd->control_streams);
      uint32_t seq = 0;
      list_for_each_entry(struct hk_cs, it, &pkt_cmd->control_streams, node)
         it->sync.seq = ++seq;
   }

   if (render_cs) {
      render_cs->sync.dep[HK_SYNC_CDM].cut = rpack_remap_pre_ptr(
         render_cs->sync.dep[HK_SYNC_CDM].cut, pre_cs, n_pre, pre_map);
      render_cs->sync.dep_ta[HK_SYNC_CDM].cut = rpack_remap_pre_ptr(
         render_cs->sync.dep_ta[HK_SYNC_CDM].cut, pre_cs, n_pre, pre_map);
   }
   for (unsigned j = 0; j < n_post; ++j) {
      post_cs[j].sync.dep[HK_SYNC_CDM].cut = rpack_remap_pre_ptr(
         post_cs[j].sync.dep[HK_SYNC_CDM].cut, pre_cs, n_pre, pre_map);
      post_cs[j].sync.dep_ta[HK_SYNC_CDM].cut = rpack_remap_pre_ptr(
         post_cs[j].sync.dep_ta[HK_SYNC_CDM].cut, pre_cs, n_pre, pre_map);
   }
   if (pkt_cmd) {
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         pkt_cmd->sync.last[k][HK_SYNC_CDM] = rpack_remap_pre_ptr(
            pkt_cmd->sync.last[k][HK_SYNC_CDM], pre_cs, n_pre, pre_map);
         pkt_cmd->sync.req[k][HK_SYNC_CDM].cut = rpack_remap_pre_ptr(
            pkt_cmd->sync.req[k][HK_SYNC_CDM].cut, pre_cs, n_pre, pre_map);
      }
      pkt_cmd->sync.req_vtx_indirect[HK_SYNC_CDM].cut = rpack_remap_pre_ptr(
         pkt_cmd->sync.req_vtx_indirect[HK_SYNC_CDM].cut, pre_cs, n_pre,
         pre_map);
      pkt_cmd->sync.last_any[HK_SYNC_CDM] = rpack_remap_pre_ptr(
         pkt_cmd->sync.last_any[HK_SYNC_CDM], pre_cs, n_pre, pre_map);
   }

   return new_n;
}

static struct hk_cs *
vdm_later_cut(struct hk_cs *a, struct hk_cs *b)
{
   return b && (!a || a->sync.seq < b->sync.seq) ? b : a;
}

static bool
vdm_find_terminate(enum agx_chip chip, struct hk_cs *cs, uint8_t **term_out,
                   uint8_t **end_out)
{
   if (cs->intra_pack.vdm_tail_terminate) {
      uint8_t *at = (uint8_t *)cs->intra_pack.vdm_tail_terminate;
      uint8_t *end = (uint8_t *)cs->intra_pack.vdm_tail_end;
      if (!end || end < at)
         return false;
      if (agx_chip_is_agx2(chip)) {
         uint32_t term[AGX_VDM_STREAM_TERMINATE_LENGTH / 4];
         agx_vdm_terminate(term);
         const size_t need =
            MAX2((size_t)AGX_VDM_STREAM_TERMINATE_LENGTH,
                 (size_t)AGX_VDM_STREAM_LINK_LENGTH);
         if ((size_t)(end - at) < need || memcmp(at, term, sizeof(term)) != 0)
            return false;
      } else {
         struct agx_vdm_stream_terminate_core terminate;
         if (!agx_vdm_stream_terminate_core_pack(chip, &terminate))
            return false;
         if ((size_t)(end - at) < AGX_VDM_STREAM_LINK_CORE_LENGTH ||
             memcmp(at, terminate.bytes, terminate.length) != 0)
            return false;
      }
      *term_out = at;
      *end_out = end;
      return true;
   }

   const uint8_t *base =
      (const uint8_t *)(cs->chunk.cpu ? cs->chunk.cpu : cs->start);
   const uint8_t *cur = (const uint8_t *)cs->current;
   const uint8_t *end = (const uint8_t *)cs->end;
   if (!base || !cur || !end || cur < base || end < cur)
      return false;

   if (agx_chip_is_agx2(chip)) {
      uint32_t term[AGX_VDM_STREAM_TERMINATE_LENGTH / 4];
      agx_vdm_terminate(term);
      if ((size_t)(cur - base) < sizeof(term))
         return false;
      uint8_t *at = (uint8_t *)(cur - sizeof(term));
      const size_t need =
         MAX2((size_t)AGX_VDM_STREAM_TERMINATE_LENGTH,
              (size_t)AGX_VDM_STREAM_LINK_LENGTH);
      if ((size_t)(end - at) < need || memcmp(at, term, sizeof(term)) != 0)
         return false;
      *term_out = at;
      *end_out = (uint8_t *)end;
      return true;
   }

   struct agx_vdm_stream_terminate_core terminate;
   if (!agx_vdm_stream_terminate_core_pack(chip, &terminate))
      return false;
   if ((size_t)(cur - base) < terminate.length)
      return false;
   uint8_t *at = (uint8_t *)(cur - terminate.length);
   if ((size_t)(end - at) < AGX_VDM_STREAM_LINK_CORE_LENGTH ||
       memcmp(at, terminate.bytes, terminate.length) != 0)
      return false;
   *term_out = at;
   *end_out = (uint8_t *)end;
   return true;
}

static uint64_t
vdm_resolve_link_target(enum agx_chip chip, struct hk_cmd_buffer *cmd,
                        const struct hk_vdm_hoist_ops *ops, uint64_t addr)
{
   if (!addr)
      return 0;

   uint64_t target = addr;
   if (ops && ops->link_target) {
      target = ops->link_target(cmd, addr);
   } else if (agx_chip_hal300_path(chip)) {
      if (!agx_m5_vdm_compact(addr, &target))
         return 0;
   }
   if (!target)
      return 0;

   if (agx_chip_is_agx2(chip))
      return target < (UINT64_C(1) << 40) ? target : 0;

   struct agx_vdm_stream_link_core link;
   return agx_vdm_stream_link_core_pack(chip, target, &link) ? target : 0;
}

static bool
vdm_write_link(enum agx_chip chip, uint8_t *term, uint64_t target)
{
   if (!term || !target)
      return false;
   if (agx_chip_is_agx2(chip)) {
      if (target >= (UINT64_C(1) << 40))
         return false;
      uint32_t link[AGX_VDM_STREAM_LINK_LENGTH / 4];
      agx_vdm_jump(link, target);
      memcpy(term, link, sizeof(link));
      return true;
   }
   struct agx_vdm_stream_link_core link;
   if (!agx_vdm_stream_link_core_pack(chip, target, &link))
      return false;
   memcpy(term, link.bytes, link.length);
   return true;
}

static bool
vdm_pass_atts_still_unaliased(const struct hk_render_pack_pass *pass)
{
   const VkImageCreateFlags unsafe_flags =
      VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
      VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
      VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
   for (unsigned i = 0; i < HK_RENDER_PACK_SLOTS; ++i) {
      if (i >= pass->color_count && i < HK_RENDER_PACK_COLORS)
         continue;
      const struct hk_render_pack_att *att = &pass->att[i];
      if (!att->iview)
         continue;
      if (att->aliasable || att->resolve_mode != VK_RESOLVE_MODE_NONE ||
          att->resolve_image || !att->image)
         return false;
      if ((att->image->create_flags & unsafe_flags) ||
          att->image->external_handle_types ||
          att->image->tiling != VK_IMAGE_TILING_OPTIMAL)
         return false;
      const struct hk_image *hk_img =
         container_of(att->image, struct hk_image, vk);
      if (hk_img->plane_count == 0 ||
          hk_img->plane_count > ARRAY_SIZE(hk_img->planes) ||
          hk_img->disjoint || hk_img->ax03)
         return false;
      if (!hk_img->swapchain_memory &&
          (!hk_img->va_bind_tracked ||
           __atomic_load_n(&hk_img->has_va_alias, __ATOMIC_SEQ_CST) != 0))
         return false;
   }
   return true;
}

static bool
vdm_stream_base_eligible(const struct hk_cmd_buffer *cmd,
                         const struct hk_cs *cs, bool require_draws)
{
   if (!cs || cs->type != HK_CS_VDM || !cs->intra_pack_valid ||
       !cs->intra_pack.all_atts_non_aliased)
      return false;
   if (require_draws && !cs->stats.cmds)
      return false;
   if (!cs->g17p_pass_begins || !cs->g17p_pass_ends)
      return false;
   if (cs->sync.kind != HK_SYNC_GFX || !cs->sync.atts_exact ||
       cs->sync.alias_image_render || cs->sync.brl_transition ||
       cs->sync.heap_slot || cs->sync.pre_count || cs->sync.pre_seq)
      return false;
   if (cs->m5_shader_writes_memory || cs->render_pack_unsafe ||
       cs->drain_render_stores_after ||
       cs->m5_read_img_view_bloom == UINT64_MAX)
      return false;
   if (cs->timestamp.start.handle || cs->timestamp.end.handle ||
       cs->timestamp.vtx_end.handle || cs->unordered_start_ts ||
       cs->g17p_timestamp_query)
      return false;
   if (cs->oq_pending_count || cs->oq_stamps.size)
      return false;
   for (unsigned i = 0; i < ARRAY_SIZE(cs->oq_stamp); ++i) {
      if (cs->oq_stamp[i].handle)
         return false;
   }
   if (cs->imm_writes.size || cs->imm_write_query_untracked ||
       cs->imm_write_query_ranges.size || cs->query_access ||
       cs->query_access_untracked || cs->query_access_ranges.size ||
       cs->query_reset_pending)
      return false;
   if (cs->calls_stream || cs->gen1_native_rq || cs->gen1_native_fragment_rq ||
       cs->gen1_native_vertex_rq || cs->alias_sites || cs->sparse_sites ||
       cs->as_build || hk_zclear_pass_has_use(&cs->zclear) ||
       cs->cclear != NULL || cs->fused_copy != NULL || cs->dead_clear != NULL)
      return false;

   if (!vdm_pass_atts_still_unaliased(&cs->intra_pack.first_pass) ||
       !vdm_pass_atts_still_unaliased(&cs->intra_pack.last_pass))
      return false;

   if (cmd->g17p_storage.dormant_open_cs == cs)
      return false;
   if (cmd->g17p_storage.dormant_intra_cb.size) {
      util_dynarray_foreach(&cmd->g17p_storage.dormant_intra_cb,
                            struct hk_g17p_storage_intra_cb_entry, e) {
         if (e->after_cs == cs)
            return false;
      }
   }
   if (cmd->sync_pass_records.size) {
      util_dynarray_foreach(&cmd->sync_pass_records,
                            struct hk_sync_pass_record, rec) {
         if ((rec->first == cs) != (rec->last == cs))
            return false;
      }
   }
   return true;
}

static uint64_t
vdm_written_bloom(const struct hk_cs *cs)
{
   uint64_t b = cs->intra_pack.color_att_bloom;
   if (cs->intra_pack.zls_modified & VK_IMAGE_ASPECT_DEPTH_BIT)
      b |= cs->intra_pack.depth_att_bloom;
   if (cs->intra_pack.zls_modified & VK_IMAGE_ASPECT_STENCIL_BIT)
      b |= cs->intra_pack.stencil_att_bloom;
   return b;
}

static uint64_t
vdm_all_att_bloom(const struct hk_cs *cs)
{
   return cs->intra_pack.color_att_bloom | cs->intra_pack.depth_att_bloom |
          cs->intra_pack.stencil_att_bloom;
}

/* Exact image/plane identity check between any attachment written by `w` and
 * any attachment (read or written) of `r`. Supplements bloom masks in case a
 * plane hash bit pattern is unexpectedly zero or collides across planes. */
static bool
vdm_written_att_hits_pass(const struct hk_cs *w,
                          const struct hk_render_pack_pass *r)
{
   const struct hk_render_pack_pass *wp[2] = {&w->intra_pack.first_pass,
                                              &w->intra_pack.last_pass};
   for (unsigned p = 0; p < 2; ++p) {
      for (unsigned i = 0; i < HK_RENDER_PACK_SLOTS; ++i) {
         if (i >= wp[p]->color_count && i < HK_RENDER_PACK_COLORS)
            continue;
         if (!wp[p]->att[i].iview || !wp[p]->att[i].image)
            continue;
         if (i == HK_RENDER_PACK_DEPTH &&
             !(w->intra_pack.zls_modified & VK_IMAGE_ASPECT_DEPTH_BIT))
            continue;
         if (i == HK_RENDER_PACK_STENCIL &&
             !(w->intra_pack.zls_modified & VK_IMAGE_ASPECT_STENCIL_BIT))
            continue;
         const struct vk_image *wi = wp[p]->att[i].image;
         const bool w_split = hk_split_depth_stencil(wi->format);
         for (unsigned j = 0; j < HK_RENDER_PACK_SLOTS; ++j) {
            if (j >= r->color_count && j < HK_RENDER_PACK_COLORS)
               continue;
            if (!r->att[j].iview || r->att[j].image != wi)
               continue;
            /* On split D/S images, depth (plane 0) and stencil (plane 1) live
             * in distinct planes and do not alias each other. */
            if (w_split &&
                ((i == HK_RENDER_PACK_DEPTH && j == HK_RENDER_PACK_STENCIL) ||
                 (i == HK_RENDER_PACK_STENCIL && j == HK_RENDER_PACK_DEPTH)))
               continue;
            return true;
         }
      }
   }
   return false;
}

static bool
vdm_streams_disjoint(const struct hk_cmd_buffer *cmd, const struct hk_cs *a,
                     const struct hk_cs *b, bool *need_frag_order,
                     bool *need_vtx_order)
{
   *need_frag_order = false;
   *need_vtx_order = false;

   if (a->reorder_fence_epoch != b->reorder_fence_epoch)
      return false;
   if (cmd->g17p_storage.uses_storage_shader &&
       (a->intra_pack.has_g17p_storage_dirty ||
        b->intra_pack.has_g17p_storage_dirty))
      return false;
   if (a->m5_read_img_view_bloom == UINT64_MAX ||
       b->m5_read_img_view_bloom == UINT64_MAX)
      return false;
   if ((a->sync.vtx_images &&
        (a->sync.vtx_img_unsafe || a->sync.vtx_img_full)) ||
       (b->sync.vtx_images &&
        (b->sync.vtx_img_unsafe || b->sync.vtx_img_full)))
      return false;

   const uint64_t a_w = vdm_written_bloom(a);
   const uint64_t a_all = vdm_all_att_bloom(a);
   const uint64_t a_rd = a->m5_read_img_view_bloom | a->sync.vtx_img_bloom;
   const uint64_t b_w = vdm_written_bloom(b);
   const uint64_t b_all = vdm_all_att_bloom(b);
   const uint64_t b_rd = b->m5_read_img_view_bloom | b->sync.vtx_img_bloom;

   /* WAW, RAW (A -> B), and WAR (B -> A) hazard checks. */
   if ((a_w & b_w) != 0)
      return false;
   if ((a_w & (b_all | b_rd)) != 0)
      return false;
   if ((b_w & (a_all | a_rd)) != 0)
      return false;
   if (vdm_written_att_hits_pass(a, &b->intra_pack.first_pass) ||
       vdm_written_att_hits_pass(a, &b->intra_pack.last_pass) ||
       vdm_written_att_hits_pass(b, &a->intra_pack.first_pass) ||
       vdm_written_att_hits_pass(b, &a->intra_pack.last_pass))
      return false;

   /* Partial renders can temporarily spill and reload even a read-only Z/S
    * attachment (zls_control_partial). When A and B share a strictly read-only
    * Z/S plane, hoisting B ahead of A is still data-race-free as long as A's
    * 3D pass (and TA if A's vertex shaders read B's read-only Z/S plane)
    * waits for B to complete first. */
   const uint64_t a_ro_zs = a_all & ~a_w;
   const uint64_t b_ro_zs = b_all & ~b_w;
   if ((a_ro_zs & (b_all | b_rd)) != 0 || (b_ro_zs & (a_all | a_rd)) != 0) {
      *need_frag_order = true;
      if ((b_ro_zs & a->sync.vtx_img_bloom) != 0 ||
          (a->sync.vtx_images && (b_ro_zs & a_rd) != 0))
         *need_vtx_order = true;
   }
   return true;
}

static bool
vdm_pass_has_no_zs(const struct hk_render_pack_pass *pass)
{
   return !pass->att[HK_RENDER_PACK_DEPTH].iview &&
          !pass->att[HK_RENDER_PACK_STENCIL].iview;
}

static bool
vdm_tile_resources_compatible(const struct hk_cs *a, const struct hk_cs *c)
{
   return a->tile_resources.stage == c->tile_resources.stage &&
          a->tile_resources.threadgroup_bytes ==
             c->tile_resources.threadgroup_bytes &&
          a->tile_resources.imageblock_bytes ==
             c->tile_resources.imageblock_bytes &&
          a->tile_resources.multisample_bytes ==
             c->tile_resources.multisample_bytes;
}

static bool
vdm_can_link(const struct hk_cmd_buffer *cmd, const struct hk_cs *a,
             const struct hk_cs *c, bool *drop_zs_case_out,
             bool *eot_changes_out, uint8_t *zs_store_drop_mask_out)
{
   *drop_zs_case_out = false;
   *eot_changes_out = false;
   *zs_store_drop_mask_out = 0;

   if (a->reorder_fence_epoch != c->reorder_fence_epoch)
      return false;
   if (a->intra_pack.has_g17p_storage_dirty &&
       cmd->g17p_storage.uses_storage_shader)
      return false;
   if (c->sync.vtx_exec)
      return false;
   if (agx_tilebuffer_spills(&a->tib) || agx_tilebuffer_spills(&c->tib))
      return false;
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (a->tib.nr_samples > 1 &&
       !hk_msaa_pass_merge_supported(dev->dev.chip, dev->dev.params.chip_id,
                                     a->tib.nr_samples, a->tib.sample_size_B))
      return false;
   if ((a->intra_pack.written_atts & c->memory_input_atts) ||
       (c->intra_pack.written_atts & a->memory_input_atts))
      return false;

   /* Cross-tile RAW (A writes -> C reads) and WAR (A reads -> C writes):
    * tiles execute independently, so another tile running C may write an
    * attachment (e.g. Z/S) while this tile is still executing A and sampling
    * that attachment from DRAM. */
   const uint64_t a_w = vdm_written_bloom(a);
   const uint64_t c_w = vdm_written_bloom(c);
   if (c->m5_read_img_view_bloom == UINT64_MAX ||
       (a_w & c->m5_read_img_view_bloom) != 0)
      return false;
   if (c->sync.vtx_images &&
       (c->sync.vtx_img_unsafe || c->sync.vtx_img_full ||
        (a_w & c->sync.vtx_img_bloom) != 0))
      return false;
   if (a->m5_read_img_view_bloom == UINT64_MAX ||
       (c_w & a->m5_read_img_view_bloom) != 0)
      return false;
   if (a->sync.vtx_images &&
       (a->sync.vtx_img_unsafe || a->sync.vtx_img_full ||
        (c_w & a->sync.vtx_img_bloom) != 0))
      return false;

   const struct hk_render_pack_pass *pa = &a->intra_pack.last_pass;
   const struct hk_render_pack_pass *pc = &c->intra_pack.first_pass;
   if ((pa->flags | pc->flags) &
       (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT))
      return false;
   if (memcmp(&pa->area, &pc->area, sizeof(pa->area)) ||
       pa->layer_count != pc->layer_count || pa->layer_count != 1 ||
       pa->view_mask != 0 || pc->view_mask != 0 ||
       pa->color_count == 0 || pa->color_count > HK_RENDER_PACK_COLORS ||
       pa->color_count != pc->color_count)
      return false;

   bool eot_changes = false;
   unsigned active_colors = 0;
   for (unsigned i = 0; i < pa->color_count; ++i) {
      const struct hk_render_pack_att *x = &pa->att[i];
      const struct hk_render_pack_att *y = &pc->att[i];
      if ((x->iview != NULL) != (y->iview != NULL))
         return false;
      if (!x->iview)
         continue;
      active_colors++;
      if (x->iview != y->iview || x->samples != y->samples)
         return false;
      if (y->load_op != VK_ATTACHMENT_LOAD_OP_LOAD)
         return false;
      const bool store_drop = x->store_op == VK_ATTACHMENT_STORE_OP_STORE &&
                              y->store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE;
      if (x->g17p_storage_decomp && !x->g17p_uncompressed_eot &&
          x->store_op == VK_ATTACHMENT_STORE_OP_STORE) {
         if (store_drop || y->g17p_uncompressed_eot)
            return false;
      }
      if (x->g17p_storage_decomp &&
          x->g17p_uncompressed_eot != y->g17p_uncompressed_eot)
         return false;
      if (y->store_op != x->store_op && !store_drop)
         return false;
      if (store_drop)
         eot_changes = true;
      if (x->resolve_mode != VK_RESOLVE_MODE_NONE ||
          y->resolve_mode != VK_RESOLVE_MODE_NONE)
         return false;
      if (x->flags != y->flags)
         return false;
      if (x->layout == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT ||
          y->layout == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT ||
          ((x->flags | y->flags) &
           VK_RENDERING_ATTACHMENT_INPUT_ATTACHMENT_FEEDBACK_BIT_KHR) ||
          x->feedback_loop || y->feedback_loop)
         return false;
   }
   if (!active_colors)
      return false;

   const bool a_has_zs = !vdm_pass_has_no_zs(pa);
   const bool c_no_zs =
      vdm_pass_has_no_zs(pc) && vdm_pass_has_no_zs(&c->intra_pack.last_pass) &&
      !effective_depth(c)->buffer && !effective_stencil(c)->buffer;
   const bool drop_zs_case = a_has_zs && c_no_zs;

   if (drop_zs_case) {
      /* Case 2: A has depth/stencil, C has NO depth/stencil attachment.
       * Borealis forces ALWAYS / no depth write / stencil KEEP when a pass has
       * no active D/S attachment; additionally requiring C to contain only
       * TRANSLUCENT draws (and no fragment depth write) ensures ISP flushes
       * A's HSR tags before C and C never alters A's tile depth/stencil. */
      if (c->vdm_has_non_translucent)
         return false;
      if (memcmp(&a->tib, &c->tib, sizeof(a->tib)))
         return false;
      if (a->cr.width != c->cr.width || a->cr.height != c->cr.height ||
          a->cr.layers != c->cr.layers ||
          a->cr.whole_attachments != c->cr.whole_attachments ||
          (!eot_changes && c->cr.process_empty_tiles &&
           !a->cr.process_empty_tiles))
         return false;
      if (a->cr.dbias_is_int != U_TRISTATE_UNSET &&
          c->cr.dbias_is_int != U_TRISTATE_UNSET &&
          a->cr.dbias_is_int != c->cr.dbias_is_int)
         return false;
      if ((!eot_changes &&
           !bg_eot_resources_equal(full_eot_main(a), full_eot_main(c))) ||
          !bg_eot_resources_equal(&a->cr.bg.partial, &c->cr.bg.partial) ||
          !bg_eot_resources_equal(full_eot_partial(a), full_eot_partial(c)))
         return false;
      if (a->render_pack_elided != c->render_pack_elided &&
          ((a->render_pack_elided && !a->render_pack_has_full_programs) ||
           (c->render_pack_elided && !c->render_pack_has_full_programs)))
         return false;
      if (a->area_x1 != c->area_x1 || a->area_y1 != c->area_y1 ||
          a->has_sample_locations != c->has_sample_locations ||
          a->ppp_multisamplectl != c->ppp_multisamplectl ||
          !vdm_tile_resources_compatible(a, c))
         return false;
      struct hk_drm_attachment_set merged = a->fragment_attachments;
      if (!attachment_set_merge(&merged, &c->fragment_attachments, false))
         return false;
   } else {
      /* Case 1: matching depth/stencil attachment presence and views, allowing
       * STORE -> NONE (keep A's store) and STORE -> DONT_CARE (adopt C's final
       * store op without resolve). */
      uint8_t zs_store_keep_mask = 0, zs_store_drop_mask = 0;
      for (unsigned i = HK_RENDER_PACK_DEPTH; i <= HK_RENDER_PACK_STENCIL; ++i) {
         const struct hk_render_pack_att *x = &pa->att[i];
         const struct hk_render_pack_att *y = &pc->att[i];
         if ((x->iview != NULL) != (y->iview != NULL))
            return false;
         if (!x->iview)
            continue;
         if (x->iview != y->iview || x->samples != y->samples ||
             y->load_op != VK_ATTACHMENT_LOAD_OP_LOAD ||
             x->resolve_mode != VK_RESOLVE_MODE_NONE ||
             y->resolve_mode != VK_RESOLVE_MODE_NONE || x->flags != y->flags)
            return false;
         const bool zs_store_drop =
            x->store_op == VK_ATTACHMENT_STORE_OP_STORE &&
            y->store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE;
         const bool zs_store_keep =
            x->store_op == VK_ATTACHMENT_STORE_OP_STORE &&
            y->store_op == VK_ATTACHMENT_STORE_OP_NONE;
         if (y->store_op != x->store_op && !zs_store_drop && !zs_store_keep)
            return false;
         const uint8_t aspect = i == HK_RENDER_PACK_DEPTH
                                   ? VK_IMAGE_ASPECT_DEPTH_BIT
                                   : VK_IMAGE_ASPECT_STENCIL_BIT;
         if (y->store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE)
            zs_store_drop_mask |= aspect;
         else if (y->store_op == VK_ATTACHMENT_STORE_OP_NONE)
            zs_store_keep_mask |= aspect;
         if (x->layout == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT ||
             y->layout == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT ||
             ((x->flags | y->flags) &
              VK_RENDERING_ATTACHMENT_INPUT_ATTACHMENT_FEEDBACK_BIT_KHR) ||
             x->feedback_loop || y->feedback_loop)
            return false;
      }

      if (memcmp(&a->tib, &c->tib, sizeof(a->tib)))
         return false;
      if (registers_differ(a, c, eot_changes,
                           zs_store_keep_mask | zs_store_drop_mask) != NULL)
         return false;
      if (a->render_pack_elided != c->render_pack_elided &&
          ((a->render_pack_elided && !a->render_pack_has_full_programs) ||
           (c->render_pack_elided && !c->render_pack_has_full_programs)))
         return false;
      if (a->area_x1 != c->area_x1 || a->area_y1 != c->area_y1 ||
          a->has_sample_locations != c->has_sample_locations ||
          a->ppp_multisamplectl != c->ppp_multisamplectl ||
          !vdm_tile_resources_compatible(a, c))
         return false;
      struct hk_drm_attachment_set merged = a->fragment_attachments;
      if (!attachment_set_merge(&merged, &c->fragment_attachments, false))
         return false;
      *zs_store_drop_mask_out = zs_store_drop_mask;
   }

   *drop_zs_case_out = drop_zs_case;
   *eot_changes_out = eot_changes;
   return true;
}

static bool
vdm_check_table_merge(const struct hk_cs *a, const struct hk_cs *c,
                      const struct hk_vdm_hoist_ops *ops, bool is_scissor,
                      bool *need_rebase_out, bool *take_c_prefix_out,
                      uint16_t *off_out)
{
   *need_rebase_out = false;
   *take_c_prefix_out = false;
   *off_out = 0;

   const struct util_dynarray *aa = is_scissor ? &a->scissor : &a->depth_bias;
   const struct util_dynarray *ca = is_scissor ? &c->scissor : &c->depth_bias;
   const struct util_dynarray *longer = NULL;
   if (hk_render_pack_array_prefix(aa, ca, &longer)) {
      *take_c_prefix_out = longer == ca && ca->size > aa->size;
      return true;
   }

   const size_t elem = is_scissor ? AGX_SCISSOR_LENGTH : AGX_DEPTH_BIAS_LENGTH;
   if (!ops || !ops->upload_table || c->dbias_scissor_sites_oom ||
       (c->stats.cmds > 0 && c->dbias_scissor_sites.size == 0) ||
       !ca->data || (aa->size && !aa->data) || (aa->size % elem) != 0 ||
       (ca->size % elem) != 0)
      return false;

   const size_t a_count = aa->size / elem;
   const size_t c_count = ca->size / elem;
   if (a_count > UINT16_MAX || c_count > UINT16_MAX - a_count)
      return false;

   util_dynarray_foreach(&c->dbias_scissor_sites,
                         struct hk_dbias_scissor_site, site) {
      const uint32_t idx = is_scissor ? site->scissor : site->depth_bias;
      if (!site->word || idx + a_count > UINT16_MAX)
         return false;
   }

   *need_rebase_out = true;
   *off_out = (uint16_t)a_count;
   return true;
}

static bool
vdm_cs_in_hoist_set(const struct hk_cs *s, const struct hk_cs *a,
                    const struct hk_cs *c, struct hk_cs *const *hoisted,
                    unsigned k)
{
   if (!s)
      return false;
   if (s == a || s == c)
      return true;
   for (unsigned i = 0; i < k; ++i) {
      if (hoisted[i] == s)
         return true;
   }
   return false;
}

static bool
vdm_try_hoist_and_link(struct hk_cmd_buffer *cmd, enum agx_chip chip,
                       const struct hk_vdm_hoist_ops *ops, struct hk_cs *a,
                       struct hk_cs *const *hoisted,
                       const bool *need_frag_order, const bool *need_vtx_order,
                       unsigned k, struct hk_cs *c)
{
   bool drop_zs_case = false, eot_changes = false;
   uint8_t zs_store_drop_mask = 0;
   if (!vdm_can_link(cmd, a, c, &drop_zs_case, &eot_changes,
                     &zs_store_drop_mask))
      return false;

   uint8_t *a_term = NULL, *a_end = NULL;
   uint8_t *c_term = NULL, *c_end = NULL;
   if (!vdm_find_terminate(chip, a, &a_term, &a_end) ||
       !vdm_find_terminate(chip, c, &c_term, &c_end))
      return false;

   const uint64_t link_target =
      vdm_resolve_link_target(chip, cmd, ops, c->addr);
   if (!link_target)
      return false;

   bool rebase_sc = false, take_c_sc = false;
   bool rebase_db = false, take_c_db = false;
   uint16_t sc_off = 0, db_off = 0;
   if (!hk_render_pack_inline_scissor_dbias(chip) &&
       (!vdm_check_table_merge(a, c, ops, true, &rebase_sc, &take_c_sc,
                               &sc_off) ||
        !vdm_check_table_merge(a, c, ops, false, &rebase_db, &take_c_db,
                               &db_off)))
      return false;

   /* Stage all fallible operations before mutating stream state or lists. */
   struct hk_drm_attachment_set merged_attachments = a->fragment_attachments;
   if (!attachment_set_merge(&merged_attachments, &c->fragment_attachments,
                             true))
      return false;

   const size_t orig_res_size = a->render_resources.size;
   const size_t orig_dbs_size = a->dbias_scissor_sites.size;
   const size_t orig_sc_size = a->scissor.size;
   const size_t orig_db_size = a->depth_bias.size;
   const size_t max_res_size =
      UINT16_MAX - sizeof(struct drm_asahi_render_program_v2);
   if (orig_res_size > max_res_size ||
       c->render_resources.size > max_res_size - orig_res_size)
      return false;
   void *res_dst = NULL;
   if (c->render_resources.size) {
      if (!c->render_resources.data)
         return false;
      res_dst = util_dynarray_grow_bytes(&a->render_resources, 1,
                                         c->render_resources.size);
      if (!res_dst)
         return false;
   }

   struct hk_dbias_scissor_site *dbs_dst = NULL;
   const unsigned c_dbs_count = util_dynarray_num_elements(
      &c->dbias_scissor_sites, struct hk_dbias_scissor_site);
   if (c_dbs_count && !a->dbias_scissor_sites_oom) {
      dbs_dst = util_dynarray_grow(&a->dbias_scissor_sites,
                                   struct hk_dbias_scissor_site, c_dbs_count);
      if (!dbs_dst) {
         if (rebase_sc || rebase_db) {
            a->render_resources.size = orig_res_size;
            return false;
         }
         a->dbias_scissor_sites_oom = true;
      }
   }

   uint64_t new_sc_gpu = a->uploaded_scissor;
   uint32_t new_sc_gpu_size = a->uploaded_scissor_size;
   uint64_t new_db_gpu = a->uploaded_zbias;
   uint32_t new_db_gpu_size = a->uploaded_zbias_size;
   const bool full_usc_state = agx_chip_native_agx3(chip);

   if (rebase_sc) {
      void *dst = util_dynarray_grow_bytes(&a->scissor, 1, c->scissor.size);
      if (!dst) {
         a->render_resources.size = orig_res_size;
         a->dbias_scissor_sites.size = orig_dbs_size;
         return false;
      }
      memcpy(dst, c->scissor.data, c->scissor.size);
      new_sc_gpu = ops->upload_table(cmd, a->scissor.data, a->scissor.size, 64,
                                     full_usc_state);
      if (!new_sc_gpu) {
         a->scissor.size = orig_sc_size;
         a->render_resources.size = orig_res_size;
         a->dbias_scissor_sites.size = orig_dbs_size;
         return false;
      }
      new_sc_gpu_size = a->scissor.size;
   } else if (take_c_sc) {
      const size_t extra = c->scissor.size - orig_sc_size;
      void *dst = util_dynarray_grow_bytes(&a->scissor, 1, extra);
      if (!dst) {
         a->render_resources.size = orig_res_size;
         a->dbias_scissor_sites.size = orig_dbs_size;
         return false;
      }
      memcpy(dst, (const uint8_t *)c->scissor.data + orig_sc_size, extra);
      new_sc_gpu = c->uploaded_scissor;
      new_sc_gpu_size = c->uploaded_scissor_size;
   }

   if (rebase_db) {
      void *dst =
         util_dynarray_grow_bytes(&a->depth_bias, 1, c->depth_bias.size);
      if (!dst) {
         a->scissor.size = orig_sc_size;
         a->render_resources.size = orig_res_size;
         a->dbias_scissor_sites.size = orig_dbs_size;
         return false;
      }
      memcpy(dst, c->depth_bias.data, c->depth_bias.size);
      new_db_gpu = ops->upload_table(cmd, a->depth_bias.data,
                                     a->depth_bias.size, 64, full_usc_state);
      if (!new_db_gpu) {
         a->depth_bias.size = orig_db_size;
         a->scissor.size = orig_sc_size;
         a->render_resources.size = orig_res_size;
         a->dbias_scissor_sites.size = orig_dbs_size;
         return false;
      }
      new_db_gpu_size = a->depth_bias.size;
   } else if (take_c_db) {
      const size_t extra = c->depth_bias.size - orig_db_size;
      void *dst = util_dynarray_grow_bytes(&a->depth_bias, 1, extra);
      if (!dst) {
         a->scissor.size = orig_sc_size;
         a->render_resources.size = orig_res_size;
         a->dbias_scissor_sites.size = orig_dbs_size;
         return false;
      }
      memcpy(dst, (const uint8_t *)c->depth_bias.data + orig_db_size, extra);
      new_db_gpu = c->uploaded_zbias;
      new_db_gpu_size = c->uploaded_zbias_size;
   }

   /* Commit: no failure paths beyond this point. */
   if (!vdm_write_link(chip, a_term, link_target)) {
      a->depth_bias.size = orig_db_size;
      a->scissor.size = orig_sc_size;
      a->render_resources.size = orig_res_size;
      a->dbias_scissor_sites.size = orig_dbs_size;
      return false;
   }

   a->stream_linked = true;
   a->chunk_only_linked = false;
   if (ops && ops->mark_linked) {
      ops->mark_linked(cmd, a_term);
      ops->mark_linked(cmd, c->start);
      if (c->chunk.cpu && c->chunk.cpu != c->start)
         ops->mark_linked(cmd, c->chunk.cpu);
      ops->mark_linked(cmd, c->current);
   }

   a->uploaded_scissor = new_sc_gpu;
   a->uploaded_scissor_size = new_sc_gpu_size;
   a->uploaded_zbias = new_db_gpu;
   a->uploaded_zbias_size = new_db_gpu_size;

   if (c->dbias_scissor_sites_oom)
      a->dbias_scissor_sites_oom = true;
   if (c_dbs_count) {
      const struct hk_dbias_scissor_site *src = c->dbias_scissor_sites.data;
      for (unsigned i = 0; i < c_dbs_count; ++i) {
         struct hk_dbias_scissor_site site = src[i];
         if (rebase_sc || rebase_db) {
            site.scissor = (uint16_t)(site.scissor + sc_off);
            site.depth_bias = (uint16_t)(site.depth_bias + db_off);
            const uint32_t packed =
               (uint32_t)site.scissor | ((uint32_t)site.depth_bias << 16);
            memcpy(site.word, &packed, sizeof(packed));
            if (ops && ops->mark_linked)
               ops->mark_linked(cmd, site.word);
         }
         if (dbs_dst)
            dbs_dst[i] = site;
      }
   }

   if (res_dst)
      memcpy(res_dst, c->render_resources.data, c->render_resources.size);

   if (k > 0) {
      hk_sync_hoist_vdm_before(cmd, a, hoisted, k, c);
      for (unsigned i = 0; i < k; ++i) {
         if (need_frag_order[i]) {
            a->sync.dep[HK_SYNC_VDM].cut =
               vdm_later_cut(a->sync.dep[HK_SYNC_VDM].cut, hoisted[i]);
         }
         if (need_vtx_order[i]) {
            a->sync.dep_ta[HK_SYNC_VDM].cut =
               vdm_later_cut(a->sync.dep_ta[HK_SYNC_VDM].cut, hoisted[i]);
         }
      }
   }
   hk_sync_merge(cmd, a, c);

   /* Restore untouched-colour elision if A and C differed. */
   if (a->render_pack_elided != c->render_pack_elided) {
      if (a->render_pack_elided) {
         a->cr.bg.main = a->render_pack_full_bg_main;
         a->cr.eot.partial = a->render_pack_full_eot_partial;
      }
      a->cr.eot.main = c->render_pack_elided ? c->render_pack_full_eot_main
                                             : c->cr.eot.main;
      a->eot_stored_mask = c->eot_stored_mask | c->render_pack_elided;
      a->eot_full_stored_mask =
         c->eot_full_stored_mask |
         (a->eot_full_stored_mask & c->render_pack_elided);
      a->render_pack_elided = 0;
      a->render_pack_has_full_programs = false;
   } else {
      a->cr.eot.main = c->cr.eot.main;
      a->eot_stored_mask = c->eot_stored_mask;
      a->eot_full_stored_mask = c->eot_full_stored_mask;
      if (a->render_pack_elided) {
         if (a->render_pack_has_full_programs &&
             c->render_pack_has_full_programs)
            a->render_pack_full_eot_main = c->render_pack_full_eot_main;
         else
            a->render_pack_has_full_programs = false;
      }
   }
   a->dead_clear = NULL;
   a->area_origin_zero &= c->area_origin_zero;
   a->has_conditional_render |= c->has_conditional_render;
   a->subrect_z_elided |= c->subrect_z_elided;
   a->m5_shader_writes_memory |= c->m5_shader_writes_memory;
   a->att_only_expose_mark =
      MAX2(a->att_only_expose_mark, c->att_only_expose_mark);
   a->att_only_expose_gen =
      MAX2(a->att_only_expose_gen, c->att_only_expose_gen);
   a->sync_event_mark = MAX2(a->sync_event_mark, c->sync_event_mark);
   a->sync_event_overflow_gen =
      MAX2(a->sync_event_overflow_gen, c->sync_event_overflow_gen);
   a->zclear_unknown_gen = MAX2(a->zclear_unknown_gen, c->zclear_unknown_gen);
   a->cover_draw = (struct hk_cover_draw){0};
   a->anatomy_covered = 0;

   /* For Case 1, reconcile ZLS elision and union depth/stencil stores; for
    * Case 2 (C has no Z/S), keep A's ZLS programming untouched. */
   if (!drop_zs_case) {
      const uint8_t zls_elided_all = a->render_pack_zls_elided_aspects &
                                     c->render_pack_zls_elided_aspects;
      const uint8_t zls_restore =
         (a->render_pack_zls_elided_aspects | c->render_pack_zls_elided_aspects) &
         ~zls_elided_all;
      const uint8_t a_restore = a->render_pack_zls_elided_aspects & zls_restore;
      if (a_restore) {
         agx_unpack(NULL, &a->cr.zls_control, ZLS_CONTROL, cur);
         agx_unpack(NULL, &a->render_pack_full_zls_control, ZLS_CONTROL, full);
         if (a_restore & VK_IMAGE_ASPECT_DEPTH_BIT) {
            a->cr.depth = a->render_pack_full_depth;
            cur.z_load = full.z_load;
            cur.z_store = false;
            cur.z_load_compress = full.z_load_compress;
            cur.z_store_compress = full.z_store_compress;
            cur.z_load_tiling = full.z_load_tiling;
            cur.z_store_tiling = full.z_store_tiling;
            cur.z_format = full.z_format;
            cur.z_resolve = full.z_resolve;
            a->zclear.depth.use = HK_ZCLEAR_USE_NONE;
         }
         if (a_restore & VK_IMAGE_ASPECT_STENCIL_BIT) {
            a->cr.stencil = a->render_pack_full_stencil;
            cur.s_load = full.s_load;
            cur.s_store = false;
            cur.s_load_compress = full.s_load_compress;
            cur.s_store_compress = full.s_store_compress;
            cur.s_load_tiling = full.s_load_tiling;
            cur.s_store_tiling = full.s_store_tiling;
            cur.s_resolve = full.s_resolve;
            a->zclear.stencil.use = HK_ZCLEAR_USE_NONE;
         }
         agx_pack(&a->cr.zls_control, ZLS_CONTROL, cfg) {
            cfg = cur;
         }
      }
      a->render_pack_zls_elided_aspects = zls_elided_all;

      agx_unpack(NULL, &a->cr.zls_control, ZLS_CONTROL, za);
      agx_unpack(NULL, &c->cr.zls_control, ZLS_CONTROL, zb);
      za.z_store |= zb.z_store;
      za.s_store |= zb.s_store;
      const uint8_t zs_drop =
         zs_store_drop_mask & ~a->render_pack_zls_elided_aspects;
      if (zs_drop) {
         const struct agx_zls_control_packed ctrl_c = effective_zls_control(c);
         agx_unpack(NULL, &ctrl_c, ZLS_CONTROL, zc_eff);
         if (zs_drop & VK_IMAGE_ASPECT_DEPTH_BIT)
            za.z_store = zc_eff.z_store;
         if (zs_drop & VK_IMAGE_ASPECT_STENCIL_BIT)
            za.s_store = zc_eff.s_store;
      }
      agx_pack(&a->cr.zls_control, ZLS_CONTROL, cfg) {
         cfg = za;
      }
      a->render_pack_zls_elided_store &= c->render_pack_zls_elided_store;
      a->render_pack_zls_elided_store &= ~zs_drop;
      if (za.z_store)
         a->render_pack_zls_elided_store &= ~VK_IMAGE_ASPECT_DEPTH_BIT;
      if (za.s_store)
         a->render_pack_zls_elided_store &= ~VK_IMAGE_ASPECT_STENCIL_BIT;
   }

   a->fragment_attachments = merged_attachments;
   a->stats.calls += c->stats.calls;
   a->stats.cmds += c->stats.cmds;
   a->stats.flushes += c->stats.flushes;
   a->stats.merged += c->stats.merged + 1u;
   a->stats.robust_index_draws += c->stats.robust_index_draws;
   a->stats.robust_index_dispatches += c->stats.robust_index_dispatches;
   a->stats.robust_index_batches += c->stats.robust_index_batches;
   a->g17p_primitive_bound =
      saturating_add(a->g17p_primitive_bound, c->g17p_primitive_bound);
   a->layer_zero_draws += c->layer_zero_draws;
   a->layer_zero_unknown |= c->layer_zero_unknown;
   a->m5_vertex_tps |= c->m5_vertex_tps;
   a->uses_sampler_heap |= c->uses_sampler_heap;
   a->g17p_mesh_output |= c->g17p_mesh_output;
   a->uses_bda |= c->uses_bda;
   a->writes_bda |= c->writes_bda;
   a->bda_mem_barrier_gen =
      MAX2(a->bda_mem_barrier_gen, c->bda_mem_barrier_gen);
   a->bda_exec_barrier_gen =
      MAX2(a->bda_exec_barrier_gen, c->bda_exec_barrier_gen);
   a->scratch.vs.main |= c->scratch.vs.main;
   a->scratch.vs.preamble |= c->scratch.vs.preamble;
   a->scratch.fs.main |= c->scratch.fs.main;
   a->scratch.fs.preamble |= c->scratch.fs.preamble;
   if (a->cr.dbias_is_int == U_TRISTATE_UNSET)
      a->cr.dbias_is_int = c->cr.dbias_is_int;
   a->cr.process_empty_tiles |= c->cr.process_empty_tiles;
   a->cr.split_empty_tiles |= c->cr.split_empty_tiles;
   a->tile_resources.primary_bytes =
      MAX2(a->tile_resources.primary_bytes, c->tile_resources.primary_bytes);
   a->tile_resources.secondary_bytes =
      MAX2(a->tile_resources.secondary_bytes,
           c->tile_resources.secondary_bytes);
   hk_g18_merge_render_resources(&a->g18_render_resources,
                                 &c->g18_render_resources);
   a->zclear_continued_ok =
      !a->m5_continued_pass || a->zclear_continued_ok;
   a->m5_continued_pass = true;
   a->m5_read_img_view_bloom |= c->m5_read_img_view_bloom;
   a->vdm_has_non_translucent |= c->vdm_has_non_translucent;
   add_anatomy(a, c);

   if (drop_zs_case) {
      const struct hk_render_pack_att saved_z =
         a->intra_pack.last_pass.att[HK_RENDER_PACK_DEPTH];
      const struct hk_render_pack_att saved_s =
         a->intra_pack.last_pass.att[HK_RENDER_PACK_STENCIL];
      a->intra_pack.last_pass = c->intra_pack.last_pass;
      a->intra_pack.last_pass.att[HK_RENDER_PACK_DEPTH] = saved_z;
      a->intra_pack.last_pass.att[HK_RENDER_PACK_STENCIL] = saved_s;
   } else {
      a->intra_pack.last_pass = c->intra_pack.last_pass;
      a->intra_pack.zls_modified |= c->intra_pack.zls_modified;
   }
   a->intra_pack.written_atts |= c->intra_pack.written_atts;
   a->intra_pack.has_g17p_storage_dirty |= c->intra_pack.has_g17p_storage_dirty;
   a->intra_pack.color_att_bloom |= c->intra_pack.color_att_bloom;
   a->intra_pack.depth_att_bloom |= c->intra_pack.depth_att_bloom;
   a->intra_pack.stencil_att_bloom |= c->intra_pack.stencil_att_bloom;
   a->intra_pack.vdm_tail_terminate = c_term;
   a->intra_pack.vdm_tail_end = c_end;

   /* Invalidate submit-time render-pack edge tracking only when an edge stream
    * itself participated in the hoist or merge; untouched CB edges stay live. */
   if (cmd->render_pack.head &&
       vdm_cs_in_hoist_set(cmd->render_pack.head_stream, a, c, hoisted, k)) {
      cmd->render_pack.head = false;
      cmd->render_pack.head_stream = NULL;
      cmd->render_pack.head_why = "hoisted pass";
   } else if (cmd->render_pack.head_stream == c) {
      cmd->render_pack.head_stream = NULL;
   }
   if (cmd->render_pack.tail_open &&
       vdm_cs_in_hoist_set(cmd->render_pack.tail_stream, a, c, hoisted, k)) {
      cmd->render_pack.tail_open = false;
      cmd->render_pack.tail_stream = NULL;
      cmd->render_pack.tail_why = "hoisted pass";
   } else if (cmd->render_pack.tail_stream == c) {
      cmd->render_pack.tail_stream = NULL;
   }

   /* Repoint any late-descriptor lazy-twin sites recorded on `c` to `a` before
    * recycling `c` so patching never dereferences a recycled control stream
    * and updates `a`'s scratch and resource state. */
   if (hk_lazy_twin_site_count(&cmd->lazy_twin_sites)) {
      hk_lazy_twin_sites_foreach(&cmd->lazy_twin_sites, site) {
         if (site->cs == c)
            site->cs = a;
      }
   }

   list_del(&c->node);
   if (ops && ops->recycle_cs)
      ops->recycle_cs(cmd, c);
   return true;
}

unsigned
hk_render_pack_reorder_vdm(struct hk_cmd_buffer *cmd,
                           const struct hk_vdm_hoist_ops *ops)
{
   if (!cmd || cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       list_is_empty(&cmd->control_streams) ||
       list_is_singular(&cmd->control_streams))
      return 0;
   if (cmd->state.alias_host_wait || cmd->state.touches_alias_fd ||
       cmd->state.deferred_clear_count || vk_command_buffer_has_error(&cmd->vk))
      return 0;

   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!dev || dev->dev.is_virtio || !hk_pass_merge_supported(dev->dev.chip))
      return 0;

   unsigned merged = 0;
   struct list_head *pos = cmd->control_streams.next;
   while (pos != &cmd->control_streams) {
      struct hk_cs *a = list_entry(pos, struct hk_cs, node);
      if (!vdm_stream_base_eligible(cmd, a, true)) {
         pos = pos->next;
         continue;
      }

      bool did_merge = false;
      struct hk_cs *hoisted[HK_VDM_HOIST_MAX_INTERVENING];
      bool need_frag_order[HK_VDM_HOIST_MAX_INTERVENING];
      bool need_vtx_order[HK_VDM_HOIST_MAX_INTERVENING];
      unsigned k = 0;
      for (struct list_head *scan = a->node.next;
           scan != &cmd->control_streams; scan = scan->next) {
         struct hk_cs *cand = list_entry(scan, struct hk_cs, node);
         if (cand->type != HK_CS_VDM)
            break;
         if (vdm_stream_base_eligible(cmd, cand, true) &&
             vdm_try_hoist_and_link(cmd, dev->dev.chip, ops, a, hoisted,
                                    need_frag_order, need_vtx_order, k, cand)) {
            merged++;
            did_merge = true;
            break;
         }
         if (k == HK_VDM_HOIST_MAX_INTERVENING)
            break;
         bool nf = false, nv = false;
         if (!vdm_stream_base_eligible(cmd, cand, false) ||
             !vdm_streams_disjoint(cmd, a, cand, &nf, &nv))
            break;
         hoisted[k] = cand;
         need_frag_order[k] = nf;
         need_vtx_order[k] = nv;
         k++;
      }

      if (!did_merge)
         pos = a->node.next;
   }
   return merged;
}
