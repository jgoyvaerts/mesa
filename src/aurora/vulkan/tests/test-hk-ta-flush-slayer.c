/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for tracked non-overlapping VK_IMAGE_CREATE_ALIAS_BIT bloom
 * tracking (Fix 1B/3A/3B), G15 indirect-groups optimal-image flush exemption
 * (Fix 3C), FS2CS CDM barrier deferral / bloom-filtered flushing (Fix 4A/4B),
 * hk_sync_hoist_cdm_before_vdm() dep_ta/vtx_dim_vdm_fallback rewriting, and
 * regression coverage that optimal-image barriers retain render->COPY WAR
 * ordering for plain buffer transfers.
 */

#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "agx_chip.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_fs2cs.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "hk_render_pack.h"
#include "hk_shader.h"
#include "hk_sync.h"
#include "util/ralloc.h"
#include "vk_alloc.h"

struct test_fixture {
   struct vk_instance instance;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct hk_cs cs;
   uint8_t stream[0x8000];
};

static void
fixture_init(struct test_fixture *f, enum agx_chip chip, uint32_t gpu_gen)
{
   memset(f, 0, sizeof(*f));

   vk_object_base_init(NULL, &f->instance.base, VK_OBJECT_TYPE_INSTANCE);
   f->instance.base.client_visible = true;
   list_inithead(&f->instance.debug_utils.callbacks);
   list_inithead(&f->instance.debug_report.callbacks);

   f->pdev.vk.instance = &f->instance;
   f->pdev.dev.chip = chip;
   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);

   f->dev.vk.physical = &f->pdev.vk;
   f->dev.dev.chip = chip;
   f->dev.dev.params.gpu_generation = gpu_gen;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.cdm_barrier_default_mask = agx2_cdm_barrier_default_word(chip);
   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   simple_mtx_init(&f->dev.image_va_binds_lock, mtx_plain);
   u_rwlock_init(&f->dev.host_alias.patch_lock);
   u_rwlock_init(&f->dev.descriptor_buffers.lock);
   list_inithead(&f->dev.descriptor_buffers.list);

   vk_object_base_init(&f->dev.vk, &f->pool.vk.base,
                       VK_OBJECT_TYPE_COMMAND_POOL);
   list_inithead(&f->pool.free_cs);

   vk_object_base_init(&f->dev.vk, &f->cmd.vk.base,
                       VK_OBJECT_TYPE_COMMAND_BUFFER);
   f->cmd.vk.pool = &f->pool.vk;
   list_inithead(&f->cmd.control_streams);
   util_dynarray_init(&f->cmd.sync_pass_records, NULL);
   f->cmd.sparse_sites = UTIL_DYNARRAY_INIT;

   f->cs.cmd = &f->cmd;
   f->cs.type = HK_CS_CDM;
   f->cs.start = f->stream;
   f->cs.current = f->stream;
   f->cs.end = f->stream + sizeof(f->stream);
}

static void
fixture_fini(struct test_fixture *f)
{
   list_for_each_entry_safe(struct hk_cs, cs, &f->pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&f->cmd.sync_pass_records);
   util_dynarray_fini(&f->cmd.sparse_sites);
   vk_object_base_finish(&f->cmd.vk.base);
   vk_object_base_finish(&f->pool.vk.base);
   u_rwlock_destroy(&f->dev.descriptor_buffers.lock);
   u_rwlock_destroy(&f->dev.host_alias.patch_lock);
   simple_mtx_destroy(&f->dev.image_va_binds_lock);
   vk_object_base_finish(&f->dev.vk.base);
   vk_object_base_finish(&f->pdev.vk.base);
   vk_object_base_finish(&f->instance.base);
}

static void
init_opt_image(struct hk_device *dev, struct hk_image *img, uint64_t addr,
               VkImageCreateFlags create_flags, bool tracked, uint32_t aliased)
{
   memset(img, 0, sizeof(*img));
   vk_object_base_init(&dev->vk, &img->vk.base, VK_OBJECT_TYPE_IMAGE);
   img->vk.create_flags = create_flags;
   img->vk.image_type = VK_IMAGE_TYPE_2D;
   img->vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   img->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img->vk.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   img->plane_count = 1;
   img->planes[0].addr = addr;
   img->va_bind_tracked = tracked;
   img->has_va_alias = aliased;
}

static void
init_image_view(struct hk_device *dev, struct hk_image_view *iv,
                struct hk_image *img)
{
   memset(iv, 0, sizeof(*iv));
   vk_object_base_init(&dev->vk, &iv->vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
   iv->vk.image = &img->vk;
   iv->vk.format = img->vk.format;
   iv->plane_count = 1;
}

static struct hk_cs *
alloc_stream(void *mem_ctx, struct hk_cmd_buffer *cmd, bool compute)
{
   struct hk_cs *cs = rzalloc(mem_ctx, struct hk_cs);
   assert(cs);
   cs->cmd = cmd;
   cs->type = compute ? HK_CS_CDM : HK_CS_VDM;
   list_addtail(&cs->node, &cmd->control_streams);
   struct hk_cs *slot = cs;
   hk_sync_stream_created(cmd, cs, &slot, compute);
   return cs;
}

static struct hk_cs *
add_render_pass(void *mem_ctx, struct hk_cmd_buffer *cmd, uint64_t att_bloom)
{
   hk_sync_begin_rendering(cmd, false);
   cmd->state.gfx.render.att_bloom = att_bloom;
   struct hk_cs *vdm = alloc_stream(mem_ctx, cmd, false);
   hk_sync_end_rendering(cmd, false);
   return vdm;
}

static VkImageMemoryBarrier2
make_img_bar(struct hk_image *img, VkPipelineStageFlags2 src_stage,
             VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage,
             VkAccessFlags2 dst_access, VkImageLayout old_layout,
             VkImageLayout new_layout)
{
   return (VkImageMemoryBarrier2){
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .srcAccessMask = src_access,
      .dstStageMask = dst_stage,
      .dstAccessMask = dst_access,
      .oldLayout = old_layout,
      .newLayout = new_layout,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(img),
   };
}

static void
reset_open_cdm_weak(struct test_fixture *f, bool fs2cs_stream)
{
   memset(f->stream, 0, sizeof(f->stream));
   memset(&f->cs, 0, sizeof(f->cs));
   f->cs.cmd = &f->cmd;
   f->cs.type = HK_CS_CDM;
   f->cs.start = f->stream;
   f->cs.current = f->stream + 64;
   f->cs.end = f->stream + sizeof(f->stream);
   f->cs.weak_barrier_end = f->cs.current;
   f->cs.app_dispatch_end = f->cs.current;
   f->cs.stats.cmds = 1;
   f->cs.sync.kind = fs2cs_stream ? HK_SYNC_GFX : HK_SYNC_COMPUTE;
   f->cs.fs2cs_flushed = false;
   f->cmd.current_cs.cs = &f->cs;
   memset(&f->cmd.state.cs, 0, sizeof(f->cmd.state.cs));
   f->cmd.linear_img_deferred_ro_tex = false;
}

/* =========================================================================
 * WAR regression: optimal-image COLOR_ATT -> COPY barrier MUST retain the
 * render wait for subsequent plain buffer transfers (vkCmdUpdateBuffer /
 * vkCmdCopyBuffer / vkCmdFillBuffer), because the image barrier's execution
 * dependency covers earlier draw stages reading buffer B -> COPY writing B.
 * ========================================================================= */
static void
test_opt_img_barrier_retains_render_war_for_buf_xfer(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G15S, 15);
   void *mem_ctx = ralloc_context(NULL);

   struct hk_image opt_img;
   init_opt_image(&f.dev, &opt_img, 0x10000000ULL, 0, false, 0);
   const uint64_t opt_bloom = hk_sync_image_bloom(opt_img.planes[0].addr);

   /* 1. Intra-CB WAR regression:
    *    R1 (reads buffer B via VB/UBO, writes color image I) ->
    *    VkImageMemoryBarrier2(I: COLOR_ATT_OUTPUT/COLOR_ATT_WRITE ->
    *                             COPY/TRANSFER_READ) ->
    *    plain buffer transfer write (vkCmdUpdateBuffer/CopyBuffer/FillBuffer)
    *    into B MUST retain the wait on R1 (VDM cut 1)! */
   struct hk_queue q;
   memset(&q, 0, sizeof(q));
   q.sync.exact_prior = true;

   hk_sync_begin_rendering(&f.cmd, false);
   f.cmd.state.gfx.render.att_bloom = opt_bloom;
   struct hk_cs *r1 = alloc_stream(mem_ctx, &f.cmd, false);
   hk_sync_vertex_vb(&f.cmd, r1);
   hk_sync_vertex_ubo(&f.cmd, r1);
   hk_sync_end_rendering(&f.cmd, false);

   VkImageMemoryBarrier2 img_to_copy = make_img_bar(
      &opt_img, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
      VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
   VkDependencyInfo dep_img = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &img_to_copy,
   };
   hk_sync_pipeline_barrier_info(&f.cmd, &dep_img, true);

   /* Plain buffer transfer write into B (img_bloom_known=true, img_bloom=0) */
   f.cmd.sync.xfer_depth = 1;
   f.cmd.sync.xfer_dst.img_bloom_known = true;
   f.cmd.sync.xfer_dst.img_bloom = 0;
   struct hk_cs *xfer_buf = alloc_stream(mem_ctx, &f.cmd, true);
   assert(xfer_buf->sync.dep[HK_SYNC_VDM].cut == r1);
   f.cmd.sync.xfer_dst.img_bloom_known = false;
   f.cmd.sync.xfer_depth = 0;

   /* Subsequent image transfer after the image barrier also waits on R1 */
   f.cmd.sync.xfer_depth = 1;
   f.cmd.sync.xfer_dst.img_bloom_known = false;
   struct hk_cs *xfer_img = alloc_stream(mem_ctx, &f.cmd, true);
   assert(xfer_img->sync.dep[HK_SYNC_VDM].cut == r1);
   f.cmd.sync.xfer_depth = 0;

   struct hk_cmd_buffer *cbs[] = {&f.cmd};
   struct hk_sync_resolved resolved[3];
   memset(resolved, 0, sizeof(resolved));
   assert(hk_sync_resolve_submit(&q, cbs, 1, false, false, 0, resolved));
   /* Stream 0: r1 (VDM 1)
    * Stream 1: xfer_buf (CDM 1): MUST wait on r1 (barrier[VDM] == 1)
    *           to preserve WAR ordering on buffer B!
    * Stream 2: xfer_img (CDM 2): MUST wait on r1 (barrier[VDM] == 1)! */
   assert(resolved[1].barrier[HK_SYNC_VDM] == 1);
   assert(resolved[2].barrier[HK_SYNC_VDM] == 1);

   /* 2. Pure-WAR image barrier (srcAccessMask == 0) also retains VDM wait */
   struct test_fixture f2;
   fixture_init(&f2, AGX_CHIP_G15S, 15);
   struct hk_cs *r1_war = add_render_pass(mem_ctx, &f2.cmd, opt_bloom);
   VkImageMemoryBarrier2 war_bar = make_img_bar(
      &opt_img, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
      VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
   VkDependencyInfo dep_war = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &war_bar,
   };
   hk_sync_pipeline_barrier_info(&f2.cmd, &dep_war, true);
   f2.cmd.sync.xfer_depth = 1;
   f2.cmd.sync.xfer_dst.img_bloom_known = true;
   f2.cmd.sync.xfer_dst.img_bloom = 0;
   struct hk_cs *xfer_war = alloc_stream(mem_ctx, &f2.cmd, true);
   assert(xfer_war->sync.dep[HK_SYNC_VDM].cut == r1_war);
   f2.cmd.sync.xfer_dst.img_bloom_known = false;
   f2.cmd.sync.xfer_depth = 0;
   fixture_fini(&f2);

   /* 3. Cross-submit WAR regression:
    *    CB1 records R1 (reading B, writing I) + COLOR_ATT -> COPY image
    *    barrier on I; CB2 records plain buffer transfer write into B.
    *    CB2's plain buffer transfer MUST retain prior wait on CB1's VDM 1! */
   struct test_fixture cb1, cb2;
   fixture_init(&cb1, AGX_CHIP_G15S, 15);
   fixture_init(&cb2, AGX_CHIP_G15S, 15);
   struct hk_queue q2;
   memset(&q2, 0, sizeof(q2));
   q2.sync.exact_prior = true;

   hk_sync_begin_rendering(&cb1.cmd, false);
   cb1.cmd.state.gfx.render.att_bloom = opt_bloom;
   struct hk_cs *cb1_r1 = alloc_stream(mem_ctx, &cb1.cmd, false);
   hk_sync_vertex_vb(&cb1.cmd, cb1_r1);
   hk_sync_end_rendering(&cb1.cmd, false);
   hk_sync_pipeline_barrier_info(&cb1.cmd, &dep_img, true);

   cb2.cmd.sync.xfer_depth = 1;
   cb2.cmd.sync.xfer_dst.img_bloom_known = true;
   cb2.cmd.sync.xfer_dst.img_bloom = 0;
   alloc_stream(mem_ctx, &cb2.cmd, true);
   cb2.cmd.sync.xfer_dst.img_bloom_known = false;
   alloc_stream(mem_ctx, &cb2.cmd, true);
   cb2.cmd.sync.xfer_depth = 0;

   struct hk_cmd_buffer *s1[] = {&cb1.cmd};
   struct hk_sync_resolved r_s1[1];
   memset(r_s1, 0, sizeof(r_s1));
   assert(hk_sync_resolve_submit(&q2, s1, 1, false, false, 0, r_s1));
   assert(q2.sync.tail[util_logbase2(HK_SYNC_XFER)][HK_SYNC_VDM] == 1);

   struct hk_cmd_buffer *s2[] = {&cb2.cmd};
   struct hk_sync_resolved r_s2[2];
   memset(r_s2, 0, sizeof(r_s2));
   assert(hk_sync_resolve_submit(&q2, s2, 1, false, false, 0, r_s2));
   assert(r_s2[0].prior[HK_SYNC_VDM] == 1);
   assert(r_s2[1].prior[HK_SYNC_VDM] == 1);

   fixture_fini(&cb1);
   fixture_fini(&cb2);
   ralloc_free(mem_ctx);
   fixture_fini(&f);
   printf("PASS test_opt_img_barrier_retains_render_war_for_buf_xfer\n");
}

/* =========================================================================
 * Fix 1B + 3A: Tracked non-overlapping VK_IMAGE_CREATE_ALIAS_BIT descriptors
 *              and att->frag / cdm->gfx bloom narrowing + stale gen fallback
 * ========================================================================= */
static void
test_fix1b_3a_tracked_alias_descriptors_and_sync(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G15S, 15);
   void *mem_ctx = ralloc_context(NULL);
   VkDevice vk_dev = hk_device_to_handle(&f.dev);

   f.dev.image_va_alias_gen = 7;
   f.dev.host_alias.dynamic = true;

   struct hk_image img_a, img_b, img_untracked, img_aliased;
   init_opt_image(&f.dev, &img_a, 0x30000000ULL, VK_IMAGE_CREATE_ALIAS_BIT,
                  true, 0);
   init_opt_image(&f.dev, &img_b, 0x40000000ULL, VK_IMAGE_CREATE_ALIAS_BIT,
                  true, 0);
   init_opt_image(&f.dev, &img_untracked, 0x50000000ULL,
                  VK_IMAGE_CREATE_ALIAS_BIT, false, 0);
   init_opt_image(&f.dev, &img_aliased, 0x60000000ULL,
                  VK_IMAGE_CREATE_ALIAS_BIT, true, 1);

   struct hk_image_view iv_a, iv_b, iv_untracked, iv_aliased;
   init_image_view(&f.dev, &iv_a, &img_a);
   init_image_view(&f.dev, &iv_b, &img_b);
   init_image_view(&f.dev, &iv_untracked, &img_untracked);
   init_image_view(&f.dev, &iv_aliased, &img_aliased);

   const uint64_t bloom_a = hk_sync_image_bloom(img_a.planes[0].addr);
   const uint64_t bloom_b = hk_sync_image_bloom(img_b.planes[0].addr);
   assert(bloom_a != 0 && bloom_b != 0 && (bloom_a & bloom_b) == 0);

   /* Create a descriptor set layout with sampled + storage image bindings
    * covering both fragment and compute stages. */
   const VkDescriptorSetLayoutBinding bindings[] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .descriptorCount = 1,
         .stageFlags =
            VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo linfo = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   };
   VkDescriptorSetLayout layout_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(vk_dev, &linfo, NULL, &layout_h) ==
          VK_SUCCESS);
   struct hk_descriptor_set_layout *layout =
      hk_descriptor_set_layout_from_handle(layout_h);

   uint8_t set_buf_b[1024], set_buf_copy[1024], set_buf_bad[1024];
   memset(set_buf_b, 0, sizeof(set_buf_b));
   memset(set_buf_copy, 0, sizeof(set_buf_copy));
   memset(set_buf_bad, 0, sizeof(set_buf_bad));

   struct hk_descriptor_set set_b, set_copy, set_bad;
   memset(&set_b, 0, sizeof(set_b));
   vk_object_base_init(&f.dev.vk, &set_b.base, VK_OBJECT_TYPE_DESCRIPTOR_SET);
   set_b.layout = layout;
   set_b.mapped_ptr = set_buf_b;
   set_b.size = sizeof(set_buf_b);

   const VkDescriptorImageInfo info_b = {
      .imageView = hk_image_view_to_handle(&iv_b),
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkDescriptorImageInfo info_a_stor = {
      .imageView = hk_image_view_to_handle(&iv_a),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkWriteDescriptorSet writes_b[] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set_b),
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &info_b,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set_b),
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo = &info_a_stor,
      },
   };
   hk_UpdateDescriptorSets(vk_dev, ARRAY_SIZE(writes_b), writes_b, 0, NULL);

   /* Contract: gfx_img_unsafe stays true (preserving existing contract), while
    * gfx_img_alias_state == gen + 1 (8), !gfx_img_alias_unsafe, and
    * gfx_img_alias_bloom == bloom_b; compute side has !cs_img_unsafe,
    * cs_img_alias_state == 8, cs_img_bloom == bloom_b | bloom_a, and
    * cs_storage_img_bloom == bloom_a. */
   assert(set_b.gfx_img_unsafe);
   assert(!set_b.gfx_img_alias_unsafe);
   assert(set_b.gfx_img_alias_state == 8);
   assert(set_b.gfx_img_alias_bloom == bloom_b);
   assert(!set_b.cs_img_unsafe);
   assert(set_b.cs_img_alias_state == 8);
   assert(set_b.cs_img_bloom == (bloom_b | bloom_a));
   assert(!set_b.cs_storage_img_unsafe);
   assert(set_b.cs_storage_img_bloom == bloom_a);

   /* vkCopyDescriptorSets must propagate alias tracking cleanly too */
   memset(&set_copy, 0, sizeof(set_copy));
   vk_object_base_init(&f.dev.vk, &set_copy.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET);
   set_copy.layout = layout;
   set_copy.mapped_ptr = set_buf_copy;
   set_copy.size = sizeof(set_buf_copy);
   const VkCopyDescriptorSet copy_b = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = hk_descriptor_set_to_handle(&set_b),
      .srcBinding = 0,
      .dstSet = hk_descriptor_set_to_handle(&set_copy),
      .dstBinding = 0,
      .descriptorCount = 1,
   };
   hk_UpdateDescriptorSets(vk_dev, 0, NULL, 1, &copy_b);
   assert(!set_copy.gfx_img_alias_unsafe);
   assert(set_copy.gfx_img_alias_state == 8);
   assert(set_copy.gfx_img_alias_bloom == bloom_b);
   assert(!set_copy.cs_img_unsafe);
   assert(set_copy.cs_img_alias_state == 8);

   /* Negative: untracked or has_va_alias==1 must poison alias tracking */
   memset(&set_bad, 0, sizeof(set_bad));
   vk_object_base_init(&f.dev.vk, &set_bad.base, VK_OBJECT_TYPE_DESCRIPTOR_SET);
   set_bad.layout = layout;
   set_bad.mapped_ptr = set_buf_bad;
   set_bad.size = sizeof(set_buf_bad);
   const VkDescriptorImageInfo info_aliased = {
      .imageView = hk_image_view_to_handle(&iv_aliased),
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkWriteDescriptorSet w_bad = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&set_bad),
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .pImageInfo = &info_aliased,
   };
   hk_UpdateDescriptorSets(vk_dev, 1, &w_bad, 0, NULL);
   assert(set_bad.gfx_img_alias_unsafe);
   assert(set_bad.cs_img_unsafe);

   /* Negative: without dynamic host-alias tracking, ALIAS_BIT compute image
    * descriptors must fail closed even on tracked non-aliasing images. */
   struct hk_descriptor_set set_no_dyn;
   memset(&set_no_dyn, 0, sizeof(set_no_dyn));
   vk_object_base_init(&f.dev.vk, &set_no_dyn.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET);
   set_no_dyn.layout = layout;
   set_no_dyn.mapped_ptr = set_buf_bad;
   set_no_dyn.size = sizeof(set_buf_bad);
   f.dev.host_alias.dynamic = false;
   const VkWriteDescriptorSet writes_no_dyn[] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set_no_dyn),
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &info_b,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set_no_dyn),
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo = &info_a_stor,
      },
   };
   hk_UpdateDescriptorSets(vk_dev, ARRAY_SIZE(writes_no_dyn), writes_no_dyn, 0,
                           NULL);
   assert(set_no_dyn.cs_img_unsafe);
   assert(set_no_dyn.cs_storage_img_unsafe);
   f.dev.host_alias.dynamic = true;

   /* Split cs_storage_img_alias_state from cs_img_alias_state:
    * A conflicting alias gen on a non-storage sampled CS image poisons
    * cs_img_unsafe / cs_img_alias_state while keeping cs_storage_img_unsafe
    * false and cs_storage_img_alias_state + cs_storage_img_bloom exact;
    * a conflicting alias gen on a storage CS image then fails closed. */
   struct hk_descriptor_set set_split;
   memset(&set_split, 0, sizeof(set_split));
   vk_object_base_init(&f.dev.vk, &set_split.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET);
   set_split.layout = layout;
   set_split.mapped_ptr = set_buf_bad;
   set_split.size = sizeof(set_buf_bad);
   const VkWriteDescriptorSet w_split_stor = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&set_split),
      .dstBinding = 1,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .pImageInfo = &info_a_stor,
   };
   hk_UpdateDescriptorSets(vk_dev, 1, &w_split_stor, 0, NULL);
   assert(!set_split.cs_img_unsafe && set_split.cs_img_alias_state == 8);
   assert(!set_split.cs_storage_img_unsafe &&
          set_split.cs_storage_img_alias_state == 8 &&
          set_split.cs_storage_img_bloom == bloom_a);

   f.dev.image_va_alias_gen = 9;
   const VkWriteDescriptorSet w_split_samp_mismatch = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&set_split),
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .pImageInfo = &info_b,
   };
   hk_UpdateDescriptorSets(vk_dev, 1, &w_split_samp_mismatch, 0, NULL);
   assert(set_split.cs_img_unsafe &&
          set_split.cs_img_alias_state == HK_VS_IMG_ALIAS_UNSAFE);
   assert(!set_split.cs_storage_img_unsafe &&
          set_split.cs_storage_img_alias_state == 8 &&
          set_split.cs_storage_img_bloom == bloom_a);

   /* Negative: conflicting alias gen on a CS storage image poisons storage. */
   hk_UpdateDescriptorSets(vk_dev, 1, &w_split_stor, 0, NULL);
   assert(set_split.cs_storage_img_unsafe &&
          set_split.cs_storage_img_alias_state == HK_VS_IMG_ALIAS_UNSAFE);
   f.dev.image_va_alias_gen = 7;

   /* Split dev->buf_img_va_alias_gen from dev->image_va_alias_gen, track
    * mem->had_image_destroy, and fail closed in hk_sync_atts_from_info() on
    * img->has_buf_va_alias. */
   {
      struct agx_bo bo1 = {0}, bo2 = {0};
      struct hk_device_memory mem1 = {0}, mem2 = {0};
      mem1.bo = &bo1;
      mem2.bo = &bo2;
      struct hk_image bimg1, bimg2;
      init_opt_image(&f.dev, &bimg1, 0x70000000ULL, 0, false, 0);
      bimg1.planes[0].mem = &mem1;
      bimg1.planes[0].bo_offset_B = 0;
      bimg1.planes[0].layout.size_B = 0x10000;
      init_opt_image(&f.dev, &bimg2, 0x71000000ULL, 0, false, 0);
      bimg2.planes[0].mem = &mem2;
      bimg2.planes[0].bo_offset_B = 0;
      bimg2.planes[0].layout.size_B = 0x10000;

      const uint64_t img_gen0 = f.dev.image_va_alias_gen;
      const uint64_t buf_gen0 = f.dev.buf_img_va_alias_gen;
      hk_sync_note_image_bind(&f.dev, &bimg1, &mem1);
      assert(bimg1.va_bind_tracked && !bimg1.has_va_alias &&
             !bimg1.has_buf_va_alias);

      struct hk_image_view biv1 = {0};
      vk_object_base_init(&f.dev.vk, &biv1.vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
      biv1.vk.image = &bimg1.vk;
      biv1.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
      const VkRenderingAttachmentInfo att1 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&biv1),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rinfo1 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att1,
      };
      struct hk_sync_att_list written = {0}, excl = {0};
      bool exact = false;
      hk_sync_atts_from_info(&rinfo1, 1, &written, &excl, &exact);
      assert(exact && written.count == 1 && excl.count == 1);

      /* Destroying an image bumps image_va_alias_gen and sets
       * mem->had_image_destroy WITHOUT bumping buf_img_va_alias_gen. */
      hk_sync_note_image_destroy(&f.dev, &bimg1);
      assert(f.dev.image_va_alias_gen == img_gen0 + 1);
      assert(f.dev.buf_img_va_alias_gen == buf_gen0);
      assert(mem1.had_image_destroy);

      /* Binding a buffer onto memory with had_image_destroy bumps
       * buf_img_va_alias_gen conservatively. */
      struct hk_buffer buf1 = {0};
      vk_object_base_init(&f.dev.vk, &buf1.vk.base, VK_OBJECT_TYPE_BUFFER);
      buf1.vk.size = 0x4000;
      hk_sync_note_buffer_va_bind(&f.dev, &buf1, &mem1, 0);
      assert(f.dev.buf_img_va_alias_gen == buf_gen0 + 1);
      hk_sync_note_buffer_destroy(&f.dev, &buf1);

      /* Overlapping buffer bind onto live image sets has_buf_va_alias, bumps
       * buf_img_va_alias_gen, and causes hk_sync_atts_from_info() to fail
       * closed (excl.count == 0). */
      hk_sync_note_image_bind(&f.dev, &bimg2, &mem2);
      struct hk_buffer buf2 = {0};
      vk_object_base_init(&f.dev.vk, &buf2.vk.base, VK_OBJECT_TYPE_BUFFER);
      buf2.vk.size = 0x4000;
      hk_sync_note_buffer_va_bind(&f.dev, &buf2, &mem2, 0x2000);
      assert(bimg2.has_buf_va_alias == 1);
      assert(f.dev.buf_img_va_alias_gen == buf_gen0 + 2);

      biv1.vk.image = &bimg2.vk;
      hk_sync_atts_from_info(&rinfo1, 1, &written, &excl, &exact);
      assert(exact && written.count == 1 && excl.count == 0);

      hk_sync_note_buffer_destroy(&f.dev, &buf2);
      hk_sync_note_image_destroy(&f.dev, &bimg2);

      /* hk_sync_note_memory_free() must bump BOTH image_va_alias_gen and
       * buf_img_va_alias_gen symmetrically when freeing image-bound memory. */
      struct agx_bo bo3 = {0};
      struct hk_device_memory mem3 = {0};
      mem3.bo = &bo3;
      struct hk_image bimg3;
      init_opt_image(&f.dev, &bimg3, 0x72000000ULL, 0, false, 0);
      bimg3.planes[0].mem = &mem3;
      bimg3.planes[0].bo_offset_B = 0;
      bimg3.planes[0].layout.size_B = 0x10000;
      hk_sync_note_image_bind(&f.dev, &bimg3, &mem3);
      const uint64_t free_img_gen0 = f.dev.image_va_alias_gen;
      const uint64_t free_buf_gen0 = f.dev.buf_img_va_alias_gen;
      hk_sync_note_memory_free(&f.dev, &mem3);
      assert(f.dev.image_va_alias_gen == free_img_gen0 + 1);
      assert(f.dev.buf_img_va_alias_gen == free_buf_gen0 + 1);

      f.dev.image_va_alias_gen = 7;
   }

   /* Regression: cs_storage_img_alias_state must be validated independently of
    * cs_img_alias_state in hk_cs_compute_image_blooms() and
    * hk_cs_compute_image_blooms_uab().
    * Setup: src binding 0 = non-eligible sampled image (cs_img_unsafe = true),
    * binding 1 = ALIAS_BIT optimal storage image B -> copy binding 1 to dst ->
    * dst has cs_img_alias_state == NONE and cs_storage_img_alias_state == gen+1.
    * On a write-only compute bind, fresh gen succeeds and notes alias_att_bloom;
    * bumping dev->image_va_alias_gen MUST reject and return UINT64_MAX! */
   {
      f.dev.image_va_alias_gen = 7;
      uint8_t src_buf[1024] = {0}, dst_buf[1024] = {0};
      struct hk_descriptor_set src_s = {0}, dst_s = {0};
      vk_object_base_init(&f.dev.vk, &src_s.base, VK_OBJECT_TYPE_DESCRIPTOR_SET);
      vk_object_base_init(&f.dev.vk, &dst_s.base, VK_OBJECT_TYPE_DESCRIPTOR_SET);
      src_s.layout = layout;
      src_s.mapped_ptr = src_buf;
      src_s.size = sizeof(src_buf);
      dst_s.layout = layout;
      dst_s.mapped_ptr = dst_buf;
      dst_s.size = sizeof(dst_buf);

      const VkDescriptorImageInfo info_untracked = {
         .imageView = hk_image_view_to_handle(&iv_untracked),
         .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      };
      const VkDescriptorImageInfo info_b_stor = {
         .imageView = hk_image_view_to_handle(&iv_b),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      const VkWriteDescriptorSet src_writes[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = hk_descriptor_set_to_handle(&src_s),
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .pImageInfo = &info_untracked,
         },
         {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = hk_descriptor_set_to_handle(&src_s),
            .dstBinding = 1,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .pImageInfo = &info_b_stor,
         },
      };
      hk_UpdateDescriptorSets(vk_dev, 2, src_writes, 0, NULL);
      assert(src_s.cs_img_unsafe);
      assert(!src_s.cs_storage_img_unsafe);
      assert(src_s.cs_storage_img_alias_state == 8);
      assert(src_s.cs_storage_img_bloom == bloom_b);

      const VkCopyDescriptorSet copy_stor = {
         .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
         .srcSet = hk_descriptor_set_to_handle(&src_s),
         .srcBinding = 1,
         .dstSet = hk_descriptor_set_to_handle(&dst_s),
         .dstBinding = 1,
         .descriptorCount = 1,
      };
      hk_UpdateDescriptorSets(vk_dev, 0, NULL, 1, &copy_stor);
      assert(dst_s.cs_img_unsafe);
      assert(dst_s.cs_img_alias_state == HK_VS_IMG_ALIAS_NONE);
      assert(!dst_s.cs_storage_img_unsafe);
      assert(dst_s.cs_storage_img_alias_state == 8);
      assert(dst_s.cs_storage_img_bloom == bloom_b);

      struct hk_shader wo_shader = {0};
      wo_shader.info.stage = MESA_SHADER_COMPUTE;
      wo_shader.info.writes_images = true;
      wo_shader.info.img_write_sets_mask = BITFIELD_BIT(0);
      wo_shader.info.img_read_sets_mask = 0;

      f.cmd.sync.used_alias_att_bloom = false;
      f.cmd.sync.alias_att_bloom_gen = 0;
      f.cmd.state.cs.descriptors.bound_sets_mask = BITFIELD_BIT(0);
      f.cmd.state.cs.descriptors.push_active = 0;
      f.cmd.state.cs.descriptors.sets[0] = &dst_s;

      uint64_t wo_ab = 0, wo_wb = 0;
      hk_cs_compute_image_blooms(&f.cmd, &wo_shader, NULL, true, false,
                                 &wo_ab, &wo_wb);
      assert(wo_wb == bloom_b && wo_ab == bloom_b);
      assert(f.cmd.sync.used_alias_att_bloom);
      assert(f.cmd.sync.alias_att_bloom_gen == 7);

      /* Stale image_va_alias_gen MUST fail closed to UINT64_MAX! */
      f.dev.image_va_alias_gen = 8;
      hk_cs_compute_image_blooms(&f.cmd, &wo_shader, NULL, true, false,
                                 &wo_ab, &wo_wb);
      assert(wo_wb == UINT64_MAX && wo_ab == UINT64_MAX);
      f.dev.image_va_alias_gen = 7;

      /* hk_cs_compute_image_blooms_uab() MUST fail closed on non-NONE
       * cs_storage_img_alias_state even when cs_img_alias_state == NONE. */
      struct hk_descriptor_set_layout uab_l = {0};
      uab_l.has_uab_cs_images = true;
      struct hk_descriptor_set uab_s = {0};
      uab_s.layout = &uab_l;
      uab_s.alloc_id = 42;
      wo_shader.info.img_read_sets_mask = BITFIELD_BIT(0);
      wo_shader.info.img_write_sets_mask = BITFIELD_BIT(1);
      f.cmd.state.cs.descriptors.bound_sets_mask =
         BITFIELD_BIT(0) | BITFIELD_BIT(1);
      f.cmd.state.cs.descriptors.sets[0] = &uab_s;
      f.cmd.state.cs.descriptors.sets[1] = &dst_s;
      bool uab_ok = true;
      uint64_t uab_base = 0;
      hk_cs_compute_image_blooms_uab(&f.cmd, &wo_shader, NULL, true, true,
                                     &wo_ab, &wo_wb, &uab_ok, &uab_base, NULL);
      assert(!uab_ok);

      /* Push descriptor variant: cs_img_alias_state == NONE,
       * cs_storage_img_alias_state == 8. */
      struct hk_push_descriptor_set *push_s = calloc(1, sizeof(*push_s));
      assert(push_s);
      push_s->cs_img_alias_state = HK_VS_IMG_ALIAS_NONE;
      push_s->cs_storage_img_alias_state = 8;
      push_s->cs_storage_img_bloom = bloom_b;
      wo_shader.info.img_read_sets_mask = 0;
      wo_shader.info.img_write_sets_mask = BITFIELD_BIT(0);
      f.cmd.state.cs.descriptors.bound_sets_mask = 0;
      f.cmd.state.cs.descriptors.push_active = BITFIELD_BIT(0);
      f.cmd.state.cs.descriptors.push[0] = push_s;
      hk_cs_compute_image_blooms(&f.cmd, &wo_shader, NULL, true, false,
                                 &wo_ab, &wo_wb);
      assert(wo_wb == bloom_b && wo_ab == bloom_b);

      f.dev.image_va_alias_gen = 8;
      hk_cs_compute_image_blooms(&f.cmd, &wo_shader, NULL, true, false,
                                 &wo_ab, &wo_wb);
      assert(wo_wb == UINT64_MAX && wo_ab == UINT64_MAX);
      f.dev.image_va_alias_gen = 7;

      wo_shader.info.img_read_sets_mask = BITFIELD_BIT(0);
      wo_shader.info.img_write_sets_mask = BITFIELD_BIT(1);
      f.cmd.state.cs.descriptors.bound_sets_mask = BITFIELD_BIT(0);
      f.cmd.state.cs.descriptors.sets[0] = &uab_s;
      f.cmd.state.cs.descriptors.push_active = BITFIELD_BIT(1);
      f.cmd.state.cs.descriptors.push[1] = push_s;
      uab_ok = true;
      hk_cs_compute_image_blooms_uab(&f.cmd, &wo_shader, NULL, true, true,
                                     &wo_ab, &wo_wb, &uab_ok, &uab_base, NULL);
      assert(!uab_ok);

      f.cmd.state.cs.descriptors.push_active = 0;
      f.cmd.state.cs.descriptors.push[0] = NULL;
      f.cmd.state.cs.descriptors.push[1] = NULL;
      f.cmd.state.cs.descriptors.sets[0] = NULL;
      f.cmd.state.cs.descriptors.sets[1] = NULL;
      free(push_s);
      vk_object_base_finish(&dst_s.base);
      vk_object_base_finish(&src_s.base);
   }

   /* Test hk_cs_compute_image_blooms() positive + stale-gen negative */
   struct hk_shader cs_shader;
   memset(&cs_shader, 0, sizeof(cs_shader));
   cs_shader.info.stage = MESA_SHADER_COMPUTE;

   f.cmd.state.cs.descriptors.bound_sets_mask = 1u << 0;
   f.cmd.state.cs.descriptors.sets[0] = &set_b;
   uint64_t ab = 0, wb = 0;
   hk_cs_compute_image_blooms(&f.cmd, &cs_shader, NULL, true, true, &ab, &wb);
   assert(ab == (bloom_b | bloom_a));
   assert(wb == bloom_a);
   assert(f.cmd.sync.used_alias_att_bloom);
   assert(f.cmd.sync.alias_att_bloom_gen == 7);

   /* Bump device alias gen -> hk_cs_compute_image_blooms MUST fail closed! */
   f.dev.image_va_alias_gen = 8;
   hk_cs_compute_image_blooms(&f.cmd, &cs_shader, NULL, true, true, &ab, &wb);
   assert(ab == UINT64_MAX);
   assert(wb == UINT64_MAX);
   f.dev.image_va_alias_gen = 7;

   /* Composition with per-shader image set isolation: UAB set 0 bound alongside
    * tracked ALIAS_BIT set 1 with img_read/write_sets_mask = BIT(1) ignores
    * UAB set 0 while tracking ALIAS_BIT set 1 and failing closed on stale gen. */
   struct hk_descriptor_set_layout uab_layout;
   memset(&uab_layout, 0, sizeof(uab_layout));
   uab_layout.has_uab_gfx_images = true;
   uab_layout.has_uab_cs_images = true;
   struct hk_descriptor_set set_uab;
   memset(&set_uab, 0, sizeof(set_uab));
   set_uab.layout = &uab_layout;

   cs_shader.info.img_read_sets_mask = BITFIELD_BIT(1);
   cs_shader.info.img_write_sets_mask = BITFIELD_BIT(1);
   f.cmd.state.cs.descriptors.bound_sets_mask =
      BITFIELD_BIT(0) | BITFIELD_BIT(1);
   f.cmd.state.cs.descriptors.sets[0] = &set_uab;
   f.cmd.state.cs.descriptors.sets[1] = &set_b;
   hk_cs_compute_image_blooms(&f.cmd, &cs_shader, NULL, true, true, &ab, &wb);
   assert(ab == (bloom_b | bloom_a));
   assert(wb == bloom_a);

   /* Stale alias gen on read-only set 0 must not poison clean write set 1! */
   f.dev.image_va_alias_gen = 8;
   cs_shader.info.img_read_sets_mask = BITFIELD_BIT(0);
   cs_shader.info.img_write_sets_mask = BITFIELD_BIT(1);
   f.cmd.state.cs.descriptors.sets[0] = &set_b;
   struct hk_descriptor_set set_clean;
   memset(&set_clean, 0, sizeof(set_clean));
   set_clean.layout = layout;
   set_clean.cs_img_bloom = bloom_a;
   set_clean.cs_storage_img_bloom = bloom_a;
   f.cmd.state.cs.descriptors.sets[1] = &set_clean;
   hk_cs_compute_image_blooms(&f.cmd, &cs_shader, NULL, true, true, &ab, &wb);
   assert(ab == UINT64_MAX);
   assert(wb == bloom_a);
   f.dev.image_va_alias_gen = 7;

   /* Restore set 0 binding for remaining sub-checks */
   cs_shader.info.img_read_sets_mask = 0;
   cs_shader.info.img_write_sets_mask = 0;
   f.cmd.state.cs.descriptors.bound_sets_mask = 1u << 0;
   f.cmd.state.cs.descriptors.sets[0] = &set_b;
   f.cmd.state.cs.descriptors.sets[1] = NULL;

   /* Test hk_note_gfx_read_images() + hk_fs2cs_read_img_scope() on set_b */
   struct hk_shader fs_shader;
   memset(&fs_shader, 0, sizeof(fs_shader));
   fs_shader.info.stage = MESA_SHADER_FRAGMENT;
   fs_shader.info.reads_images = true;

   f.cmd.state.gfx.descriptors.bound_sets_mask = 1u << 0;
   f.cmd.state.gfx.descriptors.sets[0] = &set_b;
   f.cmd.state.gfx.descriptors.non_dynbuf_generation = 1;

   uint64_t fs2cs_bloom = 0;
   uint8_t fs2cs_stages = 0;
   hk_fs2cs_read_img_scope(&f.cmd, NULL, &fs_shader, &fs2cs_bloom,
                           &fs2cs_stages);
   assert(fs2cs_bloom == bloom_b);

   /* Full Fix 1B sync test:
    *   C1 (CDM 1, writes img_a) ->
    *   ImgBar(img_a, COMPUTE -> FRAGMENT_SHADER) ->
    *   R1 (VDM 1, reads ONLY img_b via set_b)
    * With Fix 1B, R1 does NOT wait on C1 while image_va_alias_gen == 7,
    * AND MUST fall back to waiting on C1 if image_va_alias_gen bumps to 8
    * before submit! */
   struct test_fixture f_sync;
   fixture_init(&f_sync, AGX_CHIP_G15S, 15);
   f_sync.dev.image_va_alias_gen = 7;

   struct hk_cs *c1 = alloc_stream(mem_ctx, &f_sync.cmd, true);
   (void)c1;
   VkImageMemoryBarrier2 cdm_to_frag = make_img_bar(
      &img_a, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_GENERAL,
      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
   VkDependencyInfo dep_cf = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &cdm_to_frag,
   };
   hk_sync_pipeline_barrier_info(&f_sync.cmd, &dep_cf, true);

   hk_sync_begin_rendering(&f_sync.cmd, false);
   f_sync.cmd.state.gfx.render.att_bloom = hk_sync_image_bloom(0x70000000ULL);
   struct hk_cs *r1 = alloc_stream(mem_ctx, &f_sync.cmd, false);
   fs_shader.info.img_read_sets_mask = BITFIELD_BIT(1);
   f_sync.cmd.state.gfx.descriptors.bound_sets_mask =
      BITFIELD_BIT(0) | BITFIELD_BIT(1);
   f_sync.cmd.state.gfx.descriptors.sets[0] = &set_uab;
   f_sync.cmd.state.gfx.descriptors.sets[1] = &set_b;
   f_sync.cmd.state.gfx.descriptors.non_dynbuf_generation = 2;
   hk_note_gfx_read_images(&f_sync.cmd, r1, NULL, &fs_shader, false);
   assert(r1->sync.read_img_bloom == bloom_b);
   hk_sync_frag_images(&f_sync.cmd, r1, r1->sync.read_img_bloom);
   hk_sync_end_rendering(&f_sync.cmd, false);
   assert(r1->sync.cdm_ro_fallback.cut != NULL);

   struct hk_queue q_ok, q_stale;
   memset(&q_ok, 0, sizeof(q_ok));
   memset(&q_stale, 0, sizeof(q_stale));
   q_ok.sync.exact_prior = true;
   q_stale.sync.exact_prior = true;

   struct hk_cmd_buffer *cbs[] = {&f_sync.cmd};
   struct hk_sync_resolved res[2];
   memset(res, 0, sizeof(res));
   assert(hk_sync_resolve_submit(&q_ok, cbs, 1, false, false, 0, res));
   /* Disjoint tracked ALIAS_BIT read (img_b vs img_a): R1 skips C1! */
   assert(res[1].barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);

   /* Post-record alias gen bump -> stale! cdm_ro_fallback MUST restore C1! */
   f_sync.dev.image_va_alias_gen = 8;
   memset(res, 0, sizeof(res));
   assert(hk_sync_resolve_submit(&q_stale, cbs, 1, false, false, 0, res));
   assert(res[1].barrier[HK_SYNC_CDM] == 1);

   fixture_fini(&f_sync);
   vk_object_base_finish(&set_bad.base);
   vk_object_base_finish(&set_copy.base);
   vk_object_base_finish(&set_b.base);
   vk_descriptor_set_layout_unref(&f.dev.vk, &layout->vk);
   ralloc_free(mem_ctx);
   fixture_fini(&f);
   printf("PASS test_fix1b_3a_tracked_alias_descriptors_and_sync\n");
}

/* =========================================================================
 * Fix 3B + 3C: Tracked ALIAS_BIT FS2CS color-att write bloom & G15 indirect
 *              groups optimal-image flush exemption
 * ========================================================================= */
static void
test_fix3b_3c_fs2cs_att_bloom_and_g15_indirect_exempt(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G15S, 15);

   struct hk_image img_tracked, img_aliased, img_untracked, img_swap;
   init_opt_image(&f.dev, &img_tracked, 0x80000000ULL,
                  VK_IMAGE_CREATE_ALIAS_BIT, true, 0);
   init_opt_image(&f.dev, &img_aliased, 0x81000000ULL,
                  VK_IMAGE_CREATE_ALIAS_BIT, true, 1);
   init_opt_image(&f.dev, &img_untracked, 0x82000000ULL,
                  VK_IMAGE_CREATE_ALIAS_BIT, false, 0);
   init_opt_image(&f.dev, &img_swap, 0x83000000ULL, 0, true, 0);
   img_swap.swapchain_memory = true;

   struct hk_image_view iv_t, iv_a, iv_u, iv_s;
   init_image_view(&f.dev, &iv_t, &img_tracked);
   init_image_view(&f.dev, &iv_a, &img_aliased);
   init_image_view(&f.dev, &iv_u, &img_untracked);
   init_image_view(&f.dev, &iv_s, &img_swap);

   /* Fix 3B: tracked non-overlapping ALIAS_BIT returns exact bloom; aliased,
    * untracked, and swapchain fail closed to UINT64_MAX. */
   f.cmd.state.gfx.render.color_att_count = 1;
   f.cmd.state.gfx.render.color_att[0].iview = &iv_t;
   assert(hk_fs2cs_color_att_write_bloom(&f.cmd) ==
          hk_sync_image_bloom(img_tracked.planes[0].addr));

   f.cmd.state.gfx.render.color_att[0].iview = &iv_a;
   assert(hk_fs2cs_color_att_write_bloom(&f.cmd) == UINT64_MAX);

   f.cmd.state.gfx.render.color_att[0].iview = &iv_u;
   assert(hk_fs2cs_color_att_write_bloom(&f.cmd) == UINT64_MAX);

   f.cmd.state.gfx.render.color_att[0].iview = &iv_s;
   assert(hk_fs2cs_color_att_write_bloom(&f.cmd) == UINT64_MAX);

   /* Fix 3C: G15S hk_g17p_ensure_indirect_groups_flush() exempts
    * pending_image_write_flush when stream holds only optimal non-aliasing
    * images and no indirect-geom flush is pending. */
   reset_open_cdm_weak(&f, false);
   f.dev.host_alias.dynamic = true;
   f.cmd.state.cs.cdm_stream_has_images = true;
   f.cmd.state.cs.cdm_stream_optimal_images_only = true;
   f.cs.pending_image_write_flush = true;
   f.cs.pending_img_flush_bloom = hk_sync_image_bloom(img_tracked.planes[0].addr);
   const void *before = f.cs.current;
   const uint32_t flushes0 = f.cs.stats.flushes;

   hk_g17p_ensure_indirect_groups_flush(&f.cmd, &f.cs, false);
   assert(f.cs.current == before);
   assert(f.cs.stats.flushes == flushes0);
   assert(f.cs.pending_image_write_flush);
   assert(f.cmd.linear_img_deferred_ro_tex);

   /* Negative 3C.1: non-optimal images (or texel buffers) MUST flush! */
   f.cmd.state.cs.cdm_stream_optimal_images_only = false;
   hk_g17p_ensure_indirect_groups_flush(&f.cmd, &f.cs, false);
   assert(f.cs.stats.flushes == flushes0 + 1);

   /* Negative 3C.2: live linear image alias MUST flush! */
   reset_open_cdm_weak(&f, false);
   f.cmd.state.cs.cdm_stream_has_images = true;
   f.cmd.state.cs.cdm_stream_optimal_images_only = true;
   f.cs.pending_image_write_flush = true;
   f.dev.live_linear_image_buffer_aliases = 1;
   hk_g17p_ensure_indirect_groups_flush(&f.cmd, &f.cs, false);
   assert(f.cs.stats.flushes == 1);
   f.dev.live_linear_image_buffer_aliases = 0;

   /* Negative 3C.3: pending_indirect_geom_flush MUST flush even on optimal! */
   reset_open_cdm_weak(&f, false);
   f.cmd.state.cs.cdm_stream_has_images = true;
   f.cmd.state.cs.cdm_stream_optimal_images_only = true;
   f.cs.pending_image_write_flush = true;
   f.cs.pending_indirect_geom_flush = true;
   hk_g17p_ensure_indirect_groups_flush(&f.cmd, &f.cs, false);
   assert(f.cs.stats.flushes == 1);
   assert(!f.cs.pending_indirect_geom_flush);

   fixture_fini(&f);
   printf("PASS test_fix3b_3c_fs2cs_att_bloom_and_g15_indirect_exempt\n");
}

/* =========================================================================
 * Fix 4A + 4B: FS2CS pure_ssbo_weak & bloom-filtered COLOR_ATT -> FRAGMENT
 *              optimal-image barrier deferral
 * ========================================================================= */
static void
test_fix4a_4b_fs2cs_cdm_barrier_deferral(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G15S, 15);
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   struct hk_image imgs[5];
   uint64_t blooms[5];
   for (unsigned i = 0; i < 5; ++i) {
      init_opt_image(&f.dev, &imgs[i], 0x90000000ULL + i * 0x100000ULL,
                     VK_IMAGE_CREATE_ALIAS_BIT, true, 0);
      blooms[i] = hk_sync_image_bloom(imgs[i].planes[0].addr);
      assert(blooms[i] != 0);
   }

   /* 1. Fix 4A positive: pure SSBO COMPUTE -> COMPUTE barrier on an FS2CS
    *    stream with optimal-only images keeps weak ordering (0 flushes). */
   reset_open_cdm_weak(&f, true);
   f.cs.sync.kind = HK_SYNC_GFX | HK_SYNC_COMPUTE;
   f.cmd.state.cs.cdm_stream_has_images = true;
   f.cmd.state.cs.cdm_stream_optimal_images_only = true;
   f.cmd.state.cs.cdm_dirty_img_bloom = blooms[0];

   VkBufferMemoryBarrier2 ssbo_bar = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
   };
   VkDependencyInfo dep_ssbo = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &ssbo_bar,
   };
   hk_CmdPipelineBarrier2(cb, &dep_ssbo);
   assert(f.cs.stats.flushes == 0);
   assert(f.cs.strong_flush_end == NULL);

   /* Fix 4A negative: same barrier with COLOR_ATTACHMENT_OUTPUT in srcStageMask
    * (src_kinds & HK_SYNC_GFX) MUST flush! */
   reset_open_cdm_weak(&f, true);
   f.cs.sync.kind = HK_SYNC_GFX | HK_SYNC_COMPUTE;
   f.cmd.state.cs.cdm_stream_has_images = true;
   f.cmd.state.cs.cdm_stream_optimal_images_only = true;
   f.cmd.state.cs.cdm_dirty_img_bloom = blooms[0];
   ssbo_bar.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                           VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   hk_CmdPipelineBarrier2(cb, &dep_ssbo);
   assert(f.cs.stats.flushes == 1);

   /* 2. Fix 4B positive: 5-pass disjoint FS2CS COLOR_ATT -> FRAGMENT_SHADER
    *    optimal-image barrier chain defers flushes until an overlapping reader
    *    OR overlapping WAW writer arrives! */
   reset_open_cdm_weak(&f, true);
   f.cmd.state.cs.cdm_stream_has_images = true;
   f.cmd.state.cs.cdm_stream_optimal_images_only = true;
   f.cmd.state.cs.cdm_dirty_img_bloom = blooms[0];

   VkImageMemoryBarrier2 fs2cs_bar0 = make_img_bar(
      &imgs[0], VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
   VkDependencyInfo dep_fs2cs0 = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &fs2cs_bar0,
   };
   hk_CmdPipelineBarrier2(cb, &dep_fs2cs0);
   assert(f.cs.stats.flushes == 0);
   assert(f.cs.pending_gfx_visibility_flush);
   assert(f.cs.pending_gfx_vis_images_only);
   assert(f.cs.pending_image_write_flush);
   assert(f.cs.pending_img_flush_bloom == blooms[0]);

   /* Passes 1..3 read & write disjoint images -> hk_fs2cs_order_in_stream_bloom
    * MUST NOT flush! */
   struct hk_cs dummy_vdm;
   memset(&dummy_vdm, 0, sizeof(dummy_vdm));
   for (unsigned p = 1; p <= 3; ++p) {
      hk_fs2cs_order_in_stream_bloom(&f.cmd, &dummy_vdm, &f.cs, false,
                                     blooms[4], blooms[p]);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_gfx_vis_images_only);
   }

   /* Pass 4 reads img[0] (overlapping pending_img_flush_bloom) -> MUST flush! */
   hk_fs2cs_order_in_stream_bloom(&f.cmd, &dummy_vdm, &f.cs, false, blooms[0],
                                  blooms[4]);
   assert(f.cs.stats.flushes == 1);
   assert(!f.cs.pending_gfx_visibility_flush);
   assert(!f.cs.pending_gfx_vis_images_only);
   assert(!f.cs.pending_image_write_flush);
   assert(f.cs.pending_img_flush_bloom == 0);

   /* WAW overlap check: writing img[0] while img[0] is pending MUST flush! */
   reset_open_cdm_weak(&f, true);
   f.cmd.state.cs.cdm_stream_has_images = true;
   f.cmd.state.cs.cdm_stream_optimal_images_only = true;
   f.cmd.state.cs.cdm_dirty_img_bloom = blooms[0];
   hk_CmdPipelineBarrier2(cb, &dep_fs2cs0);
   assert(f.cs.stats.flushes == 0);
   hk_fs2cs_order_in_stream_bloom(&f.cmd, &dummy_vdm, &f.cs, false, blooms[4],
                                  blooms[0]);
   assert(f.cs.stats.flushes == 1);

   /* Pre-existing pending_image_write_flush with bloom == 0 (ALL) MUST NOT be
    * narrowed by fs2cs_gfx_img_defer! */
   reset_open_cdm_weak(&f, true);
   f.cmd.state.cs.cdm_stream_has_images = true;
   f.cmd.state.cs.cdm_stream_optimal_images_only = true;
   f.cmd.state.cs.cdm_dirty_img_bloom = blooms[0];
   f.cs.pending_image_write_flush = true;
   f.cs.pending_img_flush_bloom = 0;
   hk_CmdPipelineBarrier2(cb, &dep_fs2cs0);
   assert(f.cs.stats.flushes == 0);
   assert(f.cs.pending_img_flush_bloom == UINT64_MAX);

   /* Negative 4B.1: oldLayout == UNDEFINED fails closed (emits flush). */
   reset_open_cdm_weak(&f, true);
   f.cmd.state.cs.cdm_stream_has_images = true;
   f.cmd.state.cs.cdm_stream_optimal_images_only = true;
   f.cmd.state.cs.cdm_dirty_img_bloom = blooms[0];
   VkImageMemoryBarrier2 undef_bar = fs2cs_bar0;
   undef_bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   VkDependencyInfo dep_undef = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &undef_bar,
   };
   hk_CmdPipelineBarrier2(cb, &dep_undef);
   assert(f.cs.stats.flushes == 1);

   /* Negative 4B.2: dstStageMask == ALL_GRAPHICS fails closed (emits flush). */
   reset_open_cdm_weak(&f, true);
   f.cmd.state.cs.cdm_stream_has_images = true;
   f.cmd.state.cs.cdm_stream_optimal_images_only = true;
   f.cmd.state.cs.cdm_dirty_img_bloom = blooms[0];
   VkImageMemoryBarrier2 all_gfx_bar = fs2cs_bar0;
   all_gfx_bar.dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
   VkDependencyInfo dep_all_gfx = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &all_gfx_bar,
   };
   hk_CmdPipelineBarrier2(cb, &dep_all_gfx);
   assert(f.cs.stats.flushes == 1);

   /* Negative 4B.3: LINEAR image fails closed (emits flush). */
   reset_open_cdm_weak(&f, true);
   f.cmd.state.cs.cdm_stream_has_images = true;
   f.cmd.state.cs.cdm_stream_optimal_images_only = true;
   f.cmd.state.cs.cdm_dirty_img_bloom = blooms[0];
   struct hk_image lin_img;
   init_opt_image(&f.dev, &lin_img, 0xa0000000ULL, 0, false, 0);
   lin_img.vk.tiling = VK_IMAGE_TILING_LINEAR;
   VkImageMemoryBarrier2 lin_bar = make_img_bar(
      &lin_img, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
   VkDependencyInfo dep_lin = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &lin_bar,
   };
   hk_CmdPipelineBarrier2(cb, &dep_lin);
   assert(f.cs.stats.flushes == 1);

   /* Negative 4B.4: Execution-dependency chain COLOR_ATT -> FRAGMENT (deferred
    * by Fix 4B) followed by FRAGMENT -> COMPUTE MUST arm pending_gfx_chain and
    * flush on the chained barrier! */
   reset_open_cdm_weak(&f, true);
   f.cmd.state.cs.cdm_stream_has_images = true;
   f.cmd.state.cs.cdm_stream_optimal_images_only = true;
   f.cmd.state.cs.cdm_dirty_img_bloom = blooms[0];
   hk_CmdPipelineBarrier2(cb, &dep_fs2cs0);
   assert(f.cs.stats.flushes == 0);
   assert(f.cs.pending_gfx_visibility_flush);
   assert(f.cs.pending_gfx_vis_images_only);
   assert(f.cs.pending_gfx_chain == HK_SYNC_GFX_STAGE_FRAGMENT);

   VkMemoryBarrier2 chain_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .srcAccessMask = 0,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
   };
   VkDependencyInfo dep_chain = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &chain_bar,
   };
   hk_CmdPipelineBarrier2(cb, &dep_chain);
   assert(f.cs.stats.flushes == 1);
   assert(!f.cs.pending_gfx_visibility_flush);
   assert(!f.cs.pending_gfx_vis_images_only);
   assert(!f.cs.pending_image_write_flush);
   assert(f.cs.pending_gfx_chain == HK_SYNC_GFX_STAGE_NONE);

   fixture_fini(&f);
   printf("PASS test_fix4a_4b_fs2cs_cdm_barrier_deferral\n");
}

static void
test_hoist_cdm_before_vdm_rewrites_dep_ta(void)
{
   void *mem_ctx = ralloc_context(NULL);
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G15S, 15);

   struct hk_image opt_img;
   init_opt_image(&f.dev, &opt_img, 0x10000000ULL, 0, false, 0);
   const uint64_t opt_bloom = hk_sync_image_bloom(0x10000000ULL);

   /* C0 (pure buf xfer) -> R0 -> WAR barrier -> C1 (pure buf xfer waiting on
    * R0), then hoist C1 before R0 and merge C1 into C0. Neither C1->dep_ta nor
    * merged C0->dep may retain a forward reference to R0. */
   f.cmd.sync.xfer_depth = 1;
   f.cmd.sync.xfer_dst.img_bloom_known = true;
   f.cmd.sync.xfer_dst.img_bloom = 0;
   struct hk_cs *c0 = alloc_stream(mem_ctx, &f.cmd, true);
   f.cmd.sync.xfer_dst.img_bloom_known = false;
   f.cmd.sync.xfer_depth = 0;

   struct hk_cs *r0 = add_render_pass(mem_ctx, &f.cmd, opt_bloom);

   VkImageMemoryBarrier2 war_bar = make_img_bar(
      &opt_img, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
      VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
      VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
   VkDependencyInfo dep_war = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &war_bar,
   };
   hk_sync_pipeline_barrier_info(&f.cmd, &dep_war, true);

   f.cmd.sync.xfer_depth = 1;
   f.cmd.sync.xfer_dst.img_bloom_known = true;
   f.cmd.sync.xfer_dst.img_bloom = 0;
   struct hk_cs *c1 = alloc_stream(mem_ctx, &f.cmd, true);
   f.cmd.sync.xfer_dst.img_bloom_known = false;
   f.cmd.sync.xfer_depth = 0;

   assert(c1->sync.dep[HK_SYNC_VDM].cut == r0);
   assert(c1->sync.dep_ta[HK_SYNC_VDM].cut == r0);
   c1->sync.vtx_dim_vdm_fallback = r0;

   hk_sync_hoist_cdm_before_vdm(&f.cmd, r0, c1);
   assert(c1->sync.dep[HK_SYNC_VDM].cut == NULL);
   assert(c1->sync.dep_ta[HK_SYNC_VDM].cut == NULL);
   assert(c1->sync.vtx_dim_vdm_fallback == NULL);
   assert(c1->sync.seq < r0->sync.seq);

   hk_sync_merge(&f.cmd, c0, c1);
   list_del(&c1->node);
   assert(c0->sync.dep[HK_SYNC_VDM].cut == NULL);
   assert(c0->sync.dep_ta[HK_SYNC_VDM].cut == NULL);
   assert(c0->sync.vtx_dim_vdm_fallback == NULL);

   struct hk_queue q;
   memset(&q, 0, sizeof(q));
   q.sync.exact_prior = true;
   struct hk_cmd_buffer *cbs[] = {&f.cmd};
   struct hk_sync_resolved resolved[2];
   memset(resolved, 0, sizeof(resolved));
   assert(hk_sync_resolve_submit(&q, cbs, 1, false, false, 0, resolved));
   assert(resolved[0].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
   assert(resolved[1].barrier[HK_SYNC_CDM] == 1);

   fixture_fini(&f);
   ralloc_free(mem_ctx);
   printf("PASS test_hoist_cdm_before_vdm_rewrites_dep_ta\n");
}

/* =========================================================================
 * Submit-time linear-image alias handling under VK_EXT_descriptor_buffer:
 * Without dynamic host-alias patching, enabled UAB features do not imply a
 * linear alias at submit time while had_linear_shader_image == 0, EXCEPT when
 * VK_EXT_descriptor_buffer is enabled (host-signaled VkEvent / wait-before-
 * signal timeline semaphore can publish a vkGetDescriptorEXT() linear image
 * after submit). Under host_alias.dynamic, live_linear_image_buffer_aliases
 * governs both.
 * ========================================================================= */
static void
test_submit_linear_alias_descriptor_buffer_conservative(void)
{
   void *mem_ctx = ralloc_context(NULL);
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G15S, 15);
   f.dev.host_alias.dynamic = false;
   f.dev.had_linear_shader_image = 0;
   f.dev.vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind =
      true;

   struct hk_image img_a, img_b;
   init_opt_image(&f.dev, &img_a, 0x30000000ULL, 0, false, 0);
   init_opt_image(&f.dev, &img_b, 0x40000000ULL, 0, false, 0);
   const uint64_t bloom_a = hk_sync_image_bloom(img_a.planes[0].addr);
   const uint64_t bloom_b = hk_sync_image_bloom(img_b.planes[0].addr);
   assert(bloom_a != 0 && bloom_b != 0 && (bloom_a & bloom_b) == 0);

   struct hk_cs *c1 = alloc_stream(mem_ctx, &f.cmd, true);
   c1->stats.cmds = 1;
   c1->sync.cdm_pure_opt_img_cmds = 1;
   c1->sync.cdm_write_img_dims = HK_IMG_DIM_2D;
   c1->sync.cdm_write_img_bloom = bloom_a;

   VkMemoryBarrier2 bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &bar,
   };
   hk_sync_pipeline_barrier_info(&f.cmd, &dep, true);

   hk_sync_begin_rendering(&f.cmd, false);
   f.cmd.state.gfx.render.att_bloom = hk_sync_image_bloom(0x50000000ULL);
   struct hk_cs *r1 = alloc_stream(mem_ctx, &f.cmd, false);
   hk_sync_vertex_images_bloom(&f.cmd, r1, bloom_b);
   hk_sync_end_rendering(&f.cmd, false);

   struct hk_cmd_buffer *cbs[] = {&f.cmd};
   struct hk_sync_resolved res[2];
   struct hk_queue q;

   /* 1. UAB enabled, EXT_descriptor_buffer = false, had_linear_shader_image = 0:
    *    submit-time linear_alias == false -> TA skips disjoint CDM write. */
   f.dev.vk.enabled_extensions.EXT_descriptor_buffer = false;
   memset(&q, 0, sizeof(q));
   q.sync.exact_prior = true;
   memset(res, 0, sizeof(res));
   assert(hk_sync_resolve_submit(&q, cbs, 1, false, false, 0, res));
   assert(res[1].barrier[HK_SYNC_CDM] == 1);
   assert(res[1].barrier_ta[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);

   /* 2. Same setup with EXT_descriptor_buffer = true (no dynamic patching):
    *    submit-time linear_alias == true -> TA MUST conservatively wait on C1. */
   f.dev.vk.enabled_extensions.EXT_descriptor_buffer = true;
   memset(&q, 0, sizeof(q));
   q.sync.exact_prior = true;
   memset(res, 0, sizeof(res));
   assert(hk_sync_resolve_submit(&q, cbs, 1, false, false, 0, res));
   assert(res[1].barrier[HK_SYNC_CDM] == 1);
   assert(res[1].barrier_ta[HK_SYNC_CDM] == 1);

   /* 3. Under host_alias.dynamic = true with zero live linear aliases,
    *    EXT_descriptor_buffer = true allows TA skip; live alias restores wait. */
   f.dev.host_alias.dynamic = true;
   f.dev.live_linear_image_buffer_aliases = 0;
   memset(&q, 0, sizeof(q));
   q.sync.exact_prior = true;
   memset(res, 0, sizeof(res));
   assert(hk_sync_resolve_submit(&q, cbs, 1, false, false, 0, res));
   assert(res[1].barrier_ta[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);

   f.dev.live_linear_image_buffer_aliases = 1;
   memset(&q, 0, sizeof(q));
   q.sync.exact_prior = true;
   memset(res, 0, sizeof(res));
   assert(hk_sync_resolve_submit(&q, cbs, 1, false, false, 0, res));
   assert(res[1].barrier_ta[HK_SYNC_CDM] == 1);

   fixture_fini(&f);
   ralloc_free(mem_ctx);
   printf("PASS test_submit_linear_alias_descriptor_buffer_conservative\n");
}

int
main(void)
{
   test_opt_img_barrier_retains_render_war_for_buf_xfer();
   test_fix1b_3a_tracked_alias_descriptors_and_sync();
   test_fix3b_3c_fs2cs_att_bloom_and_g15_indirect_exempt();
   test_fix4a_4b_fs2cs_cdm_barrier_deferral();
   test_hoist_cdm_before_vdm_rewrites_dep_ta();
   test_submit_linear_alias_descriptor_buffer_conservative();
   printf("ALL hk_ta_flush_slayer tests PASSED\n");
   return 0;
}
