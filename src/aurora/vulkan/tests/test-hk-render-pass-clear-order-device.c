/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * The order of a render pass object after an earlier render that samples what
 * it writes (run under the no-op DRM shim, one run per chip).
 *
 * The external dependency of the render pass goes from color attachment output
 * to color attachment output. Its first scope holds the fragment shader of the
 * earlier render, and the layout transition of the attachment comes after it.
 * The driver narrows the wait of such a dependency to the renders that the pass
 * conflicts with. It can tell from the layout alone that no shader reads an
 * image in an attachment-only layout, but not that none did before the
 * transition. A transition by an image barrier is recorded; that of an
 * attachment the render pass clears comes with the attachment instead.
 *
 * A render pass that only clears may have no render of its own: a later one
 * that loads the attachment starts with the clear instead, and has to wait for
 * what the first one waited for.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_fs2cs_order_shaders.h"
#include "hk_image.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "hk_render_pass_clear_order_shaders.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <string.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static struct hk_device *dev;
static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;

static PFN_vkVoidFunction
proc(const char *name)
{
   PFN_vkVoidFunction p = gdpa(device, name);
   if (!p) {
      fprintf(stderr, "FAIL no %s\n", name);
      exit(1);
   }
   return p;
}
#define PROC(name) ((PFN_vk##name)proc("vk" #name))

#define SIZE         256
#define COLOR_FORMAT VK_FORMAT_R32_UINT

struct target {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
};

/* The attachment of the render pass that the earlier render may have read. A
 * resolve attachment is written by the resolve of a cleared one. */
enum kind { COLOR, DEPTH, STENCIL, RESOLVE, NUM_KINDS };

static const struct {
   const char *name;
   VkFormat format;
   VkImageAspectFlags aspect;
   VkImageLayout layout;
} kinds[NUM_KINDS] = {
   [COLOR] = {"color", COLOR_FORMAT, VK_IMAGE_ASPECT_COLOR_BIT,
              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
   [DEPTH] = {"depth", VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT,
              VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL},
   [STENCIL] = {"stencil", VK_FORMAT_S8_UINT, VK_IMAGE_ASPECT_STENCIL_BIT,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL},
   [RESOLVE] = {"resolve", COLOR_FORMAT, VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
};

/* How the attachment gets to its layout in the pass. */
enum transition {
   /* The render pass clears it: from VK_IMAGE_LAYOUT_GENERAL, or from
    * VK_IMAGE_LAYOUT_UNDEFINED. */
   CLEAR,
   CLEAR_UNDEFINED,
   /* The render pass loads it: the common code records an image barrier. */
   LOAD,
   /* The application records one before a render pass that clears it. */
   BARRIER,
   /* It has been in that layout from the start, and the pass clears it. */
   NO_TRANSITION,
   NUM_TRANSITIONS,
};

/* What draws to the attachment. */
enum drawn_by {
   /* The render pass above. */
   ITSELF,
   /* The render pass above only clears. Then one with another attachment as
    * well loads it. */
   LOAD_WITH_MORE,
   /* The same, but one with that attachment alone, after a render to another
    * image. */
   LOAD_AFTER_ANOTHER,
   /* The same, but one that clears it again. */
   CLEAR_AGAIN,
};

/* A render pass and framebuffers for the attachment that pass B may sample (W)
 * and for one that it does not (Y). */
static struct {
   struct target w, y, multisampled;
   VkRenderPass passes[NUM_TRANSITIONS], load;
   VkFramebuffer framebuffers[2];
   VkPipeline pipeline;
   /* With another attachment: color for depth and stencil, or else depth. */
   struct target more;
   VkRenderPass load_with_more;
   VkFramebuffer framebuffers_with_more[2];
   VkPipeline pipeline_with_more;
} objects[NUM_KINDS];

/* Sampled by the render pass itself, written by pass B, and written by a render
 * between two render passes. */
static struct target source, other, between;

/* What the driver knows of the images a pass samples: which they are, or
 * nothing, as its descriptors may still change after they are bound, or are in
 * a buffer. */
enum reads { KNOWN, UNKNOWN, BUFFER, NUM_READS };

static struct {
   VkDescriptorSetLayout set_layout;
   VkDescriptorPool pool;
   VkPipelineLayout layout;
   VkPipeline pipeline;
} binds[NUM_READS];
static VkDescriptorSet source_sets[NUM_READS];
static VkDescriptorSet w_sets[NUM_KINDS];

/* The descriptor of W, if the driver has descriptor buffers. */
static struct {
   bool supported;
   VkBuffer buffer;
   VkDeviceMemory memory;
   VkDescriptorBufferBindingInfoEXT binding;
} descriptor_buffer;

/* A depth-only render pass, which samples an image, reads a buffer or neither.
 * Then one that loads its depth and clears a color attachment. */
static VkFramebuffer depth_only_framebuffer;
static VkPipeline depth_only_pipelines[NUM_READS][2];
static VkPipeline depth_only_buffer_pipeline;
static VkPipeline add_color_pipelines[NUM_READS];

/* That color attachment: W, or an image whose memory other processes may use,
 * of which the driver keeps no hash. Or one that shares its memory with an
 * image that cannot be an attachment, or with a buffer. The driver does not
 * count these among the attachment images that a render samples. */
enum cleared {
   CLEAR_W,
   CLEAR_EXTERNAL,
   CLEAR_SHARED_WITH_IMAGE,
   CLEAR_SHARED_WITH_BUFFER,
   CLEAR_LINEAR_SHARED_WITH_BUFFER,
   CLEAR_LINEAR_SHARED_WITH_IMAGE,
   CLEAR_EXTERNAL_SHARED_WITH_BUFFER,
   CLEAR_SWAPCHAIN,
   NUM_CLEARED,
};
static struct {
   struct target target;
   VkFramebuffer framebuffer;
   struct target shared_image;
   VkBuffer shared_buffer;
   /* Of the image itself, or of what shares its memory. */
   VkDescriptorSet set;
} cleared[NUM_CLEARED];

/* The external dependency of that render pass, and what it clears from. */
enum added_by {
   /* From the fragment shader and tests to attachment accesses alone. */
   FROM_GENERAL,
   FROM_UNDEFINED,
   /* Already in COLOR_ATTACHMENT_OPTIMAL (no initial-layout transition info,
    * as in dynamic rendering or a same-layout VkRenderPass). */
   FROM_COLOR_ATT,
   /* From the depth writes to the fragment shader as well: one that the driver
    * has to keep if it continues the depth-only render. */
   AFTER_DEPTH,
   NUM_ADDED_BY,
};
static VkRenderPass add_color_passes[NUM_ADDED_BY];

static enum kind
more_kind(enum kind kind)
{
   return kind == COLOR ? DEPTH : COLOR;
}

struct test {
   const char *name;
   enum kind kind;
   enum reads reads;
   enum transition transition;
   /* Whether the pass writes W, which pass B samples if its reads are known. */
   bool write_w;
   /* Whether it waits for pass B. */
   bool waits;
   enum drawn_by drawn_by;
};

static const struct test tests[] = {
   /* The transition comes with the pass. */
   {"color, clear W", COLOR, KNOWN, CLEAR, true, true},
   {"color, clear W from UNDEFINED", COLOR, KNOWN, CLEAR_UNDEFINED, true, true},
   {"color, unknown reads, clear Y", COLOR, UNKNOWN, CLEAR, false, true},
   {"depth, unknown reads, clear Y", DEPTH, UNKNOWN, CLEAR, false, true},
   {"depth, unknown reads, clear Y from UNDEFINED", DEPTH, UNKNOWN,
    CLEAR_UNDEFINED, false, true},
   {"stencil, clear W", STENCIL, KNOWN, CLEAR, true, true},
   {"stencil, clear W from UNDEFINED", STENCIL, KNOWN, CLEAR_UNDEFINED, true,
    true},
   {"stencil, unknown reads, clear Y", STENCIL, UNKNOWN, CLEAR, false, true},
   {"resolve, clear, resolve to W", RESOLVE, KNOWN, CLEAR, true, true},
   {"resolve, unknown reads, clear, resolve to Y", RESOLVE, UNKNOWN, CLEAR,
    false, true},

   /* An image barrier records it. */
   {"color, load W", COLOR, KNOWN, LOAD, true, true},
   {"stencil, load W", STENCIL, KNOWN, LOAD, true, true},
   {"color, barrier, clear W", COLOR, KNOWN, BARRIER, true, true},
   {"stencil, barrier, clear W", STENCIL, KNOWN, BARRIER, true, true},
   {"depth, unknown reads, barrier, clear Y", DEPTH, UNKNOWN, BARRIER, false,
    true},

   /* So do these, in a render pass that leaves its clear to a later one. */
   {"color, clear W, then load with depth", COLOR, KNOWN, CLEAR, true, true,
    LOAD_WITH_MORE},
   {"color, clear W from UNDEFINED, then load with depth", COLOR, KNOWN,
    CLEAR_UNDEFINED, true, true, LOAD_WITH_MORE},
   {"color, unknown reads, clear Y, then load with depth", COLOR, UNKNOWN,
    CLEAR, false, true, LOAD_WITH_MORE},
   {"color, clear W, another render, then load", COLOR, KNOWN, CLEAR, true,
    true, LOAD_AFTER_ANOTHER},
   {"color, unknown reads, clear Y, another render, then load", COLOR, UNKNOWN,
    CLEAR, false, true, LOAD_AFTER_ANOTHER},
   {"color, clear W, then clear again", COLOR, KNOWN, CLEAR, true, true,
    CLEAR_AGAIN},
   {"depth, unknown reads, clear Y, then load with color", DEPTH, UNKNOWN,
    CLEAR, false, true, LOAD_WITH_MORE},
   {"depth, unknown reads, clear Y, another render, then load", DEPTH, UNKNOWN,
    CLEAR, false, true, LOAD_AFTER_ANOTHER},
   {"depth, unknown reads, clear Y, then clear again", DEPTH, UNKNOWN, CLEAR,
    false, true, CLEAR_AGAIN},
   {"stencil, clear W, then load with color", STENCIL, KNOWN, CLEAR, true, true,
    LOAD_WITH_MORE},
   {"stencil, clear W, another render, then load", STENCIL, KNOWN, CLEAR, true,
    true, LOAD_AFTER_ANOTHER},
   {"color, barrier, clear W, then load with depth", COLOR, KNOWN, BARRIER,
    true, true, LOAD_WITH_MORE},

   /* Pass B does not read Y. */
   {"color, clear Y, then load with depth", COLOR, KNOWN, CLEAR, false, false,
    LOAD_WITH_MORE},
   {"color, clear Y", COLOR, KNOWN, CLEAR, false, false},
   {"color, clear Y from UNDEFINED", COLOR, KNOWN, CLEAR_UNDEFINED, false,
    false},
   {"stencil, clear Y", STENCIL, KNOWN, CLEAR, false, false},

   /* The layout tells that no earlier shader read Y. */
   {"color, unknown reads, clear Y, no transition", COLOR, UNKNOWN,
    NO_TRANSITION, false, false},
   {"depth, unknown reads, clear Y, no transition", DEPTH, UNKNOWN,
    NO_TRANSITION, false, false},
   {"stencil, unknown reads, clear Y, no transition", STENCIL, UNKNOWN,
    NO_TRANSITION, false, false},
   {"color, unknown reads, clear Y, no transition, then load with depth", COLOR,
    UNKNOWN, NO_TRANSITION, false, false, LOAD_WITH_MORE},
   {"depth, unknown reads, clear Y, no transition, then load with color", DEPTH,
    UNKNOWN, NO_TRANSITION, false, false, LOAD_WITH_MORE},
};

/* CLEARED is the image the render pass clears, or what shares its memory.
 * OTHER_BUFFER reads a storage buffer in unrelated memory. */
enum sampled { NOTHING, SOURCE, OTHER_BUFFER, CLEARED };

struct added_color_test {
   const char *name;
   /* What the depth-only render samples or reads, and how it binds that. */
   enum sampled sampled;
   enum reads reads;
   enum cleared cleared;
   enum added_by added_by;
   /* How the render pass binds what it samples itself. */
   enum reads own_reads;
   /* Whether both are one render, on the chips that can add an attachment. */
   bool one_render;
};

static const struct added_color_test added_color_tests[] = {
   /* The render may have read what the pass clears. */
   {"samples W, clear W", CLEARED, KNOWN, CLEAR_W, FROM_GENERAL, KNOWN, false},
   {"samples W, clear W from UNDEFINED", CLEARED, KNOWN, CLEAR_W,
    FROM_UNDEFINED, KNOWN, false},
   {"samples W, clear W after the depth", CLEARED, KNOWN, CLEAR_W, AFTER_DEPTH,
    UNKNOWN, false},
   {"unknown reads, clear W", SOURCE, UNKNOWN, CLEAR_W, FROM_UNDEFINED, KNOWN,
    false},
   {"samples W from a buffer, clear W", CLEARED, BUFFER, CLEAR_W,
    FROM_UNDEFINED, KNOWN, false},
   {"samples an external image, clear it", CLEARED, KNOWN, CLEAR_EXTERNAL,
    FROM_UNDEFINED, KNOWN, false},
   {"samples an image, clear another in its memory", CLEARED, KNOWN,
    CLEAR_SHARED_WITH_IMAGE, FROM_UNDEFINED, KNOWN, false},
   {"reads a buffer, clear an image in its memory", CLEARED, KNOWN,
    CLEAR_SHARED_WITH_BUFFER, FROM_UNDEFINED, KNOWN, false},
   {"reads a buffer, clear a linear image in its memory", CLEARED, KNOWN,
    CLEAR_LINEAR_SHARED_WITH_BUFFER, FROM_UNDEFINED, KNOWN, false},
   {"reads a buffer, clear an external image in its memory", CLEARED, KNOWN,
    CLEAR_EXTERNAL_SHARED_WITH_BUFFER, FROM_UNDEFINED, KNOWN, false},
   {"samples a non-att image, clear a linear image in its memory", CLEARED,
    KNOWN, CLEAR_LINEAR_SHARED_WITH_IMAGE, FROM_UNDEFINED, KNOWN, false},
   {"reads a buffer, clear a linear image in COLOR_ATTACHMENT_OPTIMAL", CLEARED,
    KNOWN, CLEAR_LINEAR_SHARED_WITH_BUFFER, FROM_COLOR_ATT, KNOWN, false},
   {"reads a buffer, clear a shared optimal image in COLOR_ATTACHMENT_OPTIMAL",
    CLEARED, KNOWN, CLEAR_SHARED_WITH_BUFFER, FROM_COLOR_ATT, KNOWN, false},

   /* It did not. */
   {"samples another image, clear W", SOURCE, KNOWN, CLEAR_W, FROM_GENERAL,
    KNOWN, true},
   {"samples none, clear W from UNDEFINED", NOTHING, KNOWN, CLEAR_W,
    FROM_UNDEFINED, KNOWN, true},
   {"samples none, clear an external image", NOTHING, KNOWN, CLEAR_EXTERNAL,
    FROM_UNDEFINED, KNOWN, true},
   {"samples none, clear a linear image", NOTHING, KNOWN,
    CLEAR_LINEAR_SHARED_WITH_BUFFER, FROM_UNDEFINED, KNOWN, true},
   {"reads a buffer, clear an unaliased optimal image", OTHER_BUFFER, KNOWN,
    CLEAR_W, FROM_UNDEFINED, KNOWN, true},
   {"reads a buffer, clear a swapchain image", OTHER_BUFFER, KNOWN,
    CLEAR_SWAPCHAIN, FROM_UNDEFINED, KNOWN, true},
   {"reads a buffer, clear an unaliased optimal image in COLOR_ATTACHMENT_OPTIMAL",
    OTHER_BUFFER, KNOWN, CLEAR_W, FROM_COLOR_ATT, KNOWN, true},
   {"samples none, buffer bound, clear W", NOTHING, BUFFER, CLEAR_W,
    FROM_UNDEFINED, KNOWN, true},

   /* Nor can a shader of the pass sample its attachment, whatever is bound. */
   {"samples none, clear W after the depth, unknown reads", NOTHING, KNOWN,
    CLEAR_W, AFTER_DEPTH, UNKNOWN, true},
};

static bool failed;

static uint64_t
bloom(const struct target *t)
{
   VK_FROM_HANDLE(hk_image, image, t->image);
   return hk_sync_image_bloom(image->planes[0].addr);
}

static void
draw(VkCommandBuffer cb, VkPipeline pipeline, enum reads reads,
     VkDescriptorSet set)
{
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   if (reads == BUFFER) {
      PROC(CmdBindDescriptorBuffersEXT)(cb, 1, &descriptor_buffer.binding);
      PROC(CmdSetDescriptorBufferOffsetsEXT)(
         cb, VK_PIPELINE_BIND_POINT_GRAPHICS, binds[reads].layout, 0, 1,
         &(uint32_t){0}, &(VkDeviceSize){0});
   } else {
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  binds[reads].layout, 0, 1, &set, 0, NULL);
   }
   /* A pass of up to HK_FS2CS_MAX_TRIS triangles may run as a dispatch instead. */
   PROC(CmdDraw)(cb, 27, 1, 0, 0);
}

static void
image_barrier(VkCommandBuffer cb, const struct target *t,
              VkImageAspectFlags aspect, VkPipelineStageFlags2 src_stage,
              VkPipelineStageFlags2 dst_stage, VkImageLayout old_layout,
              VkImageLayout new_layout)
{
   const VkImageMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .dstStageMask = dst_stage,
      .oldLayout = old_layout,
      .newLayout = new_layout,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = t->image,
      .subresourceRange = {aspect, 0, 1, 0, 1},
   };
   PROC(CmdPipelineBarrier2)(cb, &(VkDependencyInfo){
                                    .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                    .imageMemoryBarrierCount = 1,
                                    .pImageMemoryBarriers = &barrier,
                                 });
}

static struct hk_cs *
last_render(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *last = NULL;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_VDM)
         last = cs;
   }
   return last;
}

static bool
has_render(struct hk_cmd_buffer *cmd, uint32_t seq)
{
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_VDM && cs->sync.seq == seq)
         return true;
   }
   return false;
}

/* A wait for a render is one for every earlier render as well. */
static bool
waits_for(const struct hk_sync_dep *dep, const struct hk_cs *render)
{
   return dep[HK_SYNC_VDM].cut &&
          dep[HK_SYNC_VDM].cut->sync.seq >= render->sync.seq;
}

static void
begin_render(VkCommandBuffer cb, const struct target *color,
             VkImageLayout layout)
{
   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = color->view,
      .imageLayout = layout,
      .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   PROC(CmdBeginRendering)(cb, &rendering);
}

static void
begin_render_pass(VkCommandBuffer cb, VkRenderPass pass, VkFramebuffer fb)
{
   const VkClearValue clears[2] = {0};
   const VkRenderPassBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = pass,
      .framebuffer = fb,
      .renderArea.extent = {SIZE, SIZE},
      .clearValueCount = ARRAY_SIZE(clears),
      .pClearValues = clears,
   };
   const VkSubpassBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO,
      .contents = VK_SUBPASS_CONTENTS_INLINE,
   };
   PROC(CmdBeginRenderPass2)(cb, &info, &begin);
}

static void
end_render_pass(VkCommandBuffer cb)
{
   const VkSubpassEndInfo end = {.sType = VK_STRUCTURE_TYPE_SUBPASS_END_INFO};
   PROC(CmdEndRenderPass2)(cb, &end);
}

static VkCommandBuffer
begin_command_buffer(VkCommandPool pool)
{
   VkCommandBuffer cb;
   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   CHECK(PROC(AllocateCommandBuffers)(device, &cai, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &bi) == VK_SUCCESS);
   return cb;
}

/* Pass B samples an image and writes another, then the render pass. */
static void
check(VkCommandPool pool, const struct test *t, bool ordered_partial_renders)
{
   const enum kind kind = t->kind;
   const VkImageAspectFlags aspect = kinds[kind].aspect;
   const struct target *target =
      t->write_w ? &objects[kind].w : &objects[kind].y;

   /* As the kernel reports it. Where partial renders are not in order, the
    * vertex half has to wait too: a partial render of the pass must not reach
    * its attachments ahead of pass B. */
   dev->load_hazard_frag = ordered_partial_renders;

   VkCommandBuffer cb = begin_command_buffer(pool);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);

   const VkPipelineStageFlags2 all = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   const struct target *const used[] = {&source, &other};
   for (unsigned i = 0; i < ARRAY_SIZE(used); ++i) {
      image_barrier(cb, used[i], VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_PIPELINE_STAGE_2_NONE, all, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_GENERAL);
   }
   image_barrier(cb, &between, VK_IMAGE_ASPECT_COLOR_BIT,
                 VK_PIPELINE_STAGE_2_NONE, all, VK_IMAGE_LAYOUT_UNDEFINED,
                 kinds[COLOR].layout);
   if (t->drawn_by == LOAD_WITH_MORE) {
      const enum kind more = more_kind(kind);
      image_barrier(cb, &objects[kind].more, kinds[more].aspect,
                    VK_PIPELINE_STAGE_2_NONE, all, VK_IMAGE_LAYOUT_UNDEFINED,
                    kinds[more].layout);
   }
   image_barrier(cb, target, aspect, VK_PIPELINE_STAGE_2_NONE, all,
                 VK_IMAGE_LAYOUT_UNDEFINED,
                 t->transition == NO_TRANSITION ? kinds[kind].layout
                                                : VK_IMAGE_LAYOUT_GENERAL);
   if (t->reads == KNOWN && !t->write_w) {
      image_barrier(cb, &objects[kind].w, aspect, VK_PIPELINE_STAGE_2_NONE, all,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
   }

   begin_render(cb, &other, VK_IMAGE_LAYOUT_GENERAL);
   draw(cb, binds[t->reads].pipeline, t->reads,
        t->reads == KNOWN ? w_sets[kind] : source_sets[UNKNOWN]);
   PROC(CmdEndRendering)(cb);
   struct hk_cs *b = last_render(cmd);
   CHECK(b);
   /* What pass B samples is as unknown to the driver as it should be. M1 and M2
    * do not narrow the wait, and keep no record of it. */
   const bool agx2 = agx_chip_is_agx2(dev->dev.chip);
   CHECK(agx2 || (t->reads == UNKNOWN
                     ? b->sync.read_img_bloom == UINT64_MAX
                     : b->sync.read_img_bloom != UINT64_MAX &&
                          (b->sync.read_img_bloom & bloom(&objects[kind].w))));

   if (t->transition == BARRIER) {
      const VkPipelineStageFlags2 stage =
         kind == DEPTH || kind == STENCIL
            ? VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                 VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT
            : VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
      image_barrier(cb, target, aspect, stage, stage, VK_IMAGE_LAYOUT_GENERAL,
                    kinds[kind].layout);
   }

   VkRenderPass pass = objects[kind].passes[t->transition];
   VkFramebuffer fb = objects[kind].framebuffers[!t->write_w];
   VkPipeline pipeline = objects[kind].pipeline;
   uint32_t clear_seq = 0;
   if (t->drawn_by != ITSELF) {
      begin_render_pass(cb, pass, fb);
      CHECK(cmd->current_cs.gfx && cmd->current_cs.gfx != b);
      clear_seq = cmd->current_cs.gfx->sync.seq;
      end_render_pass(cb);
      pass = objects[kind].load;
   }
   if (t->drawn_by == LOAD_WITH_MORE) {
      pass = objects[kind].load_with_more;
      fb = objects[kind].framebuffers_with_more[!t->write_w];
      pipeline = objects[kind].pipeline_with_more;
   } else if (t->drawn_by == LOAD_AFTER_ANOTHER) {
      const VkMemoryBarrier2 barrier = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      };
      PROC(CmdPipelineBarrier2)(cb,
                                &(VkDependencyInfo){
                                   .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                   .memoryBarrierCount = 1,
                                   .pMemoryBarriers = &barrier,
                                });
      begin_render(cb, &between, kinds[COLOR].layout);
      draw(cb, binds[KNOWN].pipeline, KNOWN, source_sets[KNOWN]);
      PROC(CmdEndRendering)(cb);
   } else if (t->drawn_by == CLEAR_AGAIN) {
      pass = objects[kind].passes[NO_TRANSITION];
   }

   begin_render_pass(cb, pass, fb);
   draw(cb, pipeline, KNOWN, source_sets[KNOWN]);
   struct hk_cs *c = cmd->current_cs.gfx;
   CHECK(c && c != b && c == last_render(cmd));
   end_render_pass(cb);

   /* The driver may also keep the render of a clear and wait for it, and so for
    * everything before it. */
   const bool kept_clear = t->drawn_by != ITSELF && c->sync.seq != clear_seq &&
                           has_render(cmd, clear_seq);
   const bool expected = t->waits || agx2 || kept_clear;
   const bool waits = waits_for(c->sync.dep, b);
   bool ok = waits == expected;

   /* The common code's image barrier names the stages of the old layout, which
    * is a dependency of another kind: it always leaves the vertex half free. */
   const bool narrowed = !agx2 && t->transition != LOAD && kind != RESOLVE;
   const bool vertex_waits = waits_for(c->sync.dep_ta, b);
   if (narrowed)
      ok &= vertex_waits == (expected && !ordered_partial_renders);

   printf("%s %-48s%s%s %s%s, expected to %s\n", ok ? "ok  " : "FAIL", t->name,
          ordered_partial_renders ? " (ordered partial renders)" : "",
          kept_clear ? " (kept the clear)" : "", waits ? "waits" : "overlaps",
          vertex_waits ? " in both halves" : "", expected ? "wait" : "overlap");
   failed |= !ok;

   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
}

/* A depth-only render, then a render pass that loads its depth and clears a
 * color attachment. It must not join a render that reads that image or its
 * memory: this reads it until its last tile, and a tile that is done could
 * write the image before that. Otherwise it has to: apart from each other, they
 * store the depth and load it again. In a command buffer of its own, as an
 * earlier pass that wrote the image would keep them apart too. */
static void
check_added_color(VkCommandPool pool, const struct added_color_test *t)
{
   if (t->reads == BUFFER && !descriptor_buffer.supported) {
      printf("skip depth-only render %s\n", t->name);
      return;
   }

   const bool shares_image = t->cleared == CLEAR_SHARED_WITH_IMAGE ||
                             t->cleared == CLEAR_LINEAR_SHARED_WITH_IMAGE;
   const bool shares_buffer = t->cleared == CLEAR_SHARED_WITH_BUFFER ||
                              t->cleared == CLEAR_LINEAR_SHARED_WITH_BUFFER ||
                              t->cleared == CLEAR_EXTERNAL_SHARED_WITH_BUFFER;
   const struct target *depth = &objects[COLOR].more;
   VkCommandBuffer cb = begin_command_buffer(pool);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   const VkPipelineStageFlags2 all = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   /* An image that shares its memory is not in use until the pass clears it. */
   const struct target *const used[] = {
      &source,
      shares_image    ? &cleared[t->cleared].shared_image
      : shares_buffer ? NULL
                      : &cleared[t->cleared].target,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(used); ++i) {
      if (!used[i])
         continue;
      image_barrier(cb, used[i], VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_PIPELINE_STAGE_2_NONE, all, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_GENERAL);
   }
   image_barrier(cb, depth, VK_IMAGE_ASPECT_DEPTH_BIT, VK_PIPELINE_STAGE_2_NONE,
                 all, VK_IMAGE_LAYOUT_UNDEFINED, kinds[DEPTH].layout);

   VkPipeline pipeline = depth_only_pipelines[t->reads][t->sampled != NOTHING];
   VkDescriptorSet set = source_sets[t->reads];
   if (t->sampled == OTHER_BUFFER) {
      pipeline = depth_only_buffer_pipeline;
      set = cleared[CLEAR_SHARED_WITH_BUFFER].set;
   } else if (t->sampled == CLEARED) {
      set = cleared[t->cleared].set;
      if (shares_buffer)
         pipeline = depth_only_buffer_pipeline;
   }
   begin_render_pass(cb, objects[DEPTH].passes[NO_TRANSITION],
                     depth_only_framebuffer);
   draw(cb, pipeline, t->reads, set);
   end_render_pass(cb);
   struct hk_cs *b = last_render(cmd);
   CHECK(b);
   /* What it samples is as known to the driver as it should be: it would not be
    * if the driver found the read to be dead. M1 and M2 keep no record. */
   const bool agx2 = agx_chip_is_agx2(dev->dev.chip);
   const uint64_t read = b->m5_read_img_view_bloom;
   if (t->sampled == NOTHING || t->sampled == OTHER_BUFFER ||
       (t->sampled == CLEARED && (shares_image || shares_buffer)))
      CHECK(read == 0);
   else if (t->reads != KNOWN ||
            (t->sampled == CLEARED && t->cleared == CLEAR_EXTERNAL))
      CHECK(agx2 || read == UINT64_MAX);
   else
      CHECK(agx2 ||
            read == bloom(t->sampled == CLEARED ? &cleared[t->cleared].target
                                                : &source));

   begin_render_pass(cb, add_color_passes[t->added_by],
                     cleared[t->cleared].framebuffer);
   draw(cb, add_color_pipelines[t->own_reads], t->own_reads,
        source_sets[t->own_reads]);
   struct hk_cs *c = cmd->current_cs.gfx;
   CHECK(c && c == last_render(cmd));
   end_render_pass(cb);

   /* M1 and M2 do not add an attachment to a render that has draws. */
   const bool expected = t->one_render && !agx2;
   const bool one_render = c == b;
   const bool waits = !one_render && waits_for(c->sync.dep, b);
   const bool ok = one_render ? expected : !expected && waits;
   printf("%s depth-only render %-52s: %s, expected %s\n", ok ? "ok  " : "FAIL",
          t->name,
          one_render ? "one render"
          : waits    ? "waits"
                     : "overlaps",
          expected ? "one render" : "to wait");
   failed |= !ok;

   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
}

static VkImage
create_image_ex(enum kind kind, VkSampleCountFlagBits samples,
                VkImageUsageFlags usage, VkImageTiling tiling,
                VkExternalMemoryHandleTypeFlags handles)
{
   const VkExternalMemoryImageCreateInfo external_info = {
      .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
      .handleTypes = handles,
   };
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .pNext = handles ? &external_info : NULL,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = kinds[kind].format,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = samples,
      .tiling = tiling,
      .usage = usage,
   };
   VkImage image;
   CHECK(PROC(CreateImage)(device, &info, NULL, &image) == VK_SUCCESS);
   return image;
}

static VkImage
create_image(enum kind kind, VkSampleCountFlagBits samples,
             VkImageUsageFlags usage, VkExternalMemoryHandleTypeFlags handles)
{
   return create_image_ex(kind, samples, usage, VK_IMAGE_TILING_OPTIMAL,
                          handles);
}

static VkDeviceMemory
allocate(VkDeviceSize size, uint32_t types,
         VkExternalMemoryHandleTypeFlags handles)
{
   const VkExportMemoryAllocateInfo export_info = {
      .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
      .handleTypes = handles,
   };
   CHECK(types);
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = handles ? &export_info : NULL,
      .allocationSize = size,
      .memoryTypeIndex = ffs(types) - 1,
   };
   VkDeviceMemory memory;
   CHECK(PROC(AllocateMemory)(device, &mai, NULL, &memory) == VK_SUCCESS);
   return memory;
}

static VkImageView
bind_and_view(enum kind kind, VkImage image, VkDeviceMemory memory)
{
   CHECK(PROC(BindImageMemory)(device, image, memory, 0) == VK_SUCCESS);
   const VkImageViewCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = kinds[kind].format,
      .subresourceRange = {kinds[kind].aspect, 0, 1, 0, 1},
   };
   VkImageView view;
   CHECK(PROC(CreateImageView)(device, &info, NULL, &view) == VK_SUCCESS);
   return view;
}

static struct target
create_target_with_handles(enum kind kind, VkSampleCountFlagBits samples,
                           VkExternalMemoryHandleTypeFlags handles)
{
   const bool zs = kind == DEPTH || kind == STENCIL;
   struct target t = {
      .image = create_image(kind, samples,
                            VK_IMAGE_USAGE_SAMPLED_BIT |
                               (zs ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                                   : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT),
                            handles),
   };
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, t.image, &req);
   t.memory = allocate(req.size, req.memoryTypeBits, handles);
   t.view = bind_and_view(kind, t.image, t.memory);
   return t;
}

static struct target
create_target(enum kind kind, VkSampleCountFlagBits samples)
{
   return create_target_with_handles(kind, samples, 0);
}

static void
destroy_target(const struct target *t)
{
   PROC(DestroyImageView)(device, t->view, NULL);
   PROC(DestroyImage)(device, t->image, NULL);
   PROC(FreeMemory)(device, t->memory, NULL);
}

/* The driver tells the images a render samples from others by a hash of their
 * address. Take one that it can tell from another. */
static struct target
create_target_apart(enum kind kind, const struct target *from)
{
   struct target discarded[64];
   unsigned ndiscarded = 0;
   struct target t = create_target(kind, VK_SAMPLE_COUNT_1_BIT);
   while (bloom(&t) == bloom(from) && ndiscarded < ARRAY_SIZE(discarded)) {
      discarded[ndiscarded++] = t;
      t = create_target(kind, VK_SAMPLE_COUNT_1_BIT);
   }
   for (unsigned i = 0; i < ndiscarded; ++i)
      destroy_target(&discarded[i]);
   CHECK(bloom(&t) != bloom(from));
   return t;
}

static VkShaderModule
shader_module(const uint32_t *code, size_t size)
{
   const VkShaderModuleCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkShaderModule module;
   CHECK(PROC(CreateShaderModule)(device, &info, NULL, &module) == VK_SUCCESS);
   return module;
}

/* For a render pass object, or for dynamic rendering without one. The fragment
 * shader is optional. */
static VkPipeline
create_pipeline(VkShaderModule vs, VkShaderModule fs, VkPipelineLayout layout,
                enum kind kind, bool color, VkRenderPass rp)
{
   const VkPipelineShaderStageCreateInfo stages[] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vs,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = fs,
         .pName = "main",
      },
   };
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkViewport viewport = {.width = SIZE, .height = SIZE, .maxDepth = 1};
   const VkRect2D scissor = {.extent = {SIZE, SIZE}};
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &viewport,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .lineWidth = 1,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples =
         kind == RESOLVE ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT,
   };
   const VkStencilOpState replace = {
      .failOp = VK_STENCIL_OP_REPLACE,
      .passOp = VK_STENCIL_OP_REPLACE,
      .depthFailOp = VK_STENCIL_OP_REPLACE,
      .compareOp = VK_COMPARE_OP_ALWAYS,
      .compareMask = 0xff,
      .writeMask = 0xff,
      .reference = 1,
   };
   const VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = kind == DEPTH,
      .depthWriteEnable = kind == DEPTH,
      .depthCompareOp = VK_COMPARE_OP_ALWAYS,
      .stencilTestEnable = kind == STENCIL,
      .front = replace,
      .back = replace,
   };
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = color ? 1 : 0,
      .pAttachments = &blend,
   };
   const VkFormat format = COLOR_FORMAT;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = color ? 1 : 0,
      .pColorAttachmentFormats = &format,
      .depthAttachmentFormat =
         kind == DEPTH ? kinds[DEPTH].format : VK_FORMAT_UNDEFINED,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = rp ? NULL : &rendering,
      .flags = layout == binds[BUFFER].layout
                  ? VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT
                  : 0,
      .stageCount = fs ? 2 : 1,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pDepthStencilState = &ds,
      .pColorBlendState = &cb,
      .layout = layout,
      .renderPass = rp,
   };
   VkPipeline p;
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                       &p) == VK_SUCCESS);
   return p;
}

static void
create_binds(enum reads reads, VkShaderModule vs, VkShaderModule fs)
{
   const bool update_after_bind = reads == UNKNOWN;
   /* An image, and where the depth-only render reads one, a buffer. */
   const uint32_t binding_count = reads == KNOWN ? 2 : 1;
   const VkDescriptorBindingFlags flags[2] = {
      update_after_bind ? VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT : 0,
   };
   const VkDescriptorSetLayoutBindingFlagsCreateInfo flags_info = {
      .sType =
         VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = binding_count,
      .pBindingFlags = flags,
   };
   const VkDescriptorSetLayoutBinding bindings[] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo set_layout_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &flags_info,
      .flags = update_after_bind
                  ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT
               : reads == BUFFER
                  ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT
                  : 0,
      .bindingCount = binding_count,
      .pBindings = bindings,
   };
   CHECK(PROC(CreateDescriptorSetLayout)(device, &set_layout_info, NULL,
                                         &binds[reads].set_layout) ==
         VK_SUCCESS);
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &binds[reads].set_layout,
   };
   CHECK(PROC(CreatePipelineLayout)(device, &layout_info, NULL,
                                    &binds[reads].layout) == VK_SUCCESS);
   binds[reads].pipeline =
      create_pipeline(vs, fs, binds[reads].layout, COLOR, true, VK_NULL_HANDLE);
   if (reads == BUFFER)
      return;

   /* For the source, W of each kind, what else the depth-only render reads,
    * and the lazy-clear / carried-Z/S / carried non_att_visible device tests. */
   const uint32_t max_sets = 1 + NUM_KINDS + NUM_CLEARED + 20;
   const VkDescriptorPoolSize pool_sizes[] = {
      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, max_sets},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, max_sets},
   };
   const VkDescriptorPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = update_after_bind
                  ? VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT
                  : 0,
      .maxSets = max_sets,
      .poolSizeCount = binding_count,
      .pPoolSizes = pool_sizes,
   };
   CHECK(PROC(CreateDescriptorPool)(device, &pool_info, NULL,
                                    &binds[reads].pool) == VK_SUCCESS);
}

static VkDescriptorSet
allocate_set(enum reads reads)
{
   const VkDescriptorSetAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = binds[reads].pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &binds[reads].set_layout,
   };
   VkDescriptorSet set;
   CHECK(PROC(AllocateDescriptorSets)(device, &info, &set) == VK_SUCCESS);
   return set;
}

static VkDescriptorSet
create_set(enum reads reads, VkSampler sampler, const struct target *t)
{
   const VkDescriptorSet set = allocate_set(reads);
   const VkDescriptorImageInfo image_info = {
      .sampler = sampler,
      .imageView = t->view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = &image_info,
   };
   PROC(UpdateDescriptorSets)(device, 1, &write, 0, NULL);
   return set;
}

static VkDescriptorSet
create_buffer_set(VkBuffer buffer)
{
   const VkDescriptorSet set = allocate_set(KNOWN);
   const VkDescriptorBufferInfo buffer_info = {
      .buffer = buffer,
      .range = VK_WHOLE_SIZE,
   };
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .dstBinding = 1,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &buffer_info,
   };
   PROC(UpdateDescriptorSets)(device, 1, &write, 0, NULL);
   return set;
}

static void
create_descriptor_buffer(size_t descriptor_size, VkSampler sampler,
                         const struct target *t)
{
   const VkDescriptorSetLayout set_layout = binds[BUFFER].set_layout;
   VkDeviceSize size, offset;
   PROC(GetDescriptorSetLayoutSizeEXT)(device, set_layout, &size);
   PROC(GetDescriptorSetLayoutBindingOffsetEXT)(device, set_layout, 0, &offset);
   const VkBufferUsageFlags usage =
      VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
      VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT |
      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = usage,
   };
   VkBuffer buffer;
   CHECK(PROC(CreateBuffer)(device, &info, NULL, &buffer) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, buffer, &req);
   const struct hk_physical_device *pdev = hk_device_physical(dev);
   uint32_t type = 0;
   while (!(req.memoryTypeBits & BITFIELD_BIT(type)) ||
          !(pdev->mem_types[type].propertyFlags &
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
      ++type;
      CHECK(type < pdev->mem_type_count);
   }
   const VkMemoryAllocateFlagsInfo flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &flags,
      .allocationSize = req.size,
      .memoryTypeIndex = type,
   };
   VkDeviceMemory memory;
   CHECK(PROC(AllocateMemory)(device, &mai, NULL, &memory) == VK_SUCCESS);
   CHECK(PROC(BindBufferMemory)(device, buffer, memory, 0) == VK_SUCCESS);

   const VkDescriptorImageInfo image_info = {
      .sampler = sampler,
      .imageView = t->view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkDescriptorGetInfoEXT get = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .data.pCombinedImageSampler = &image_info,
   };
   void *map;
   CHECK(PROC(MapMemory)(device, memory, 0, VK_WHOLE_SIZE, 0, &map) ==
         VK_SUCCESS);
   PROC(GetDescriptorEXT)(device, &get, descriptor_size, (char *)map + offset);
   PROC(UnmapMemory)(device, memory);

   const VkBufferDeviceAddressInfo address = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = buffer,
   };
   descriptor_buffer.buffer = buffer;
   descriptor_buffer.memory = memory;
   descriptor_buffer.binding = (VkDescriptorBufferBindingInfoEXT){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
      .address = PROC(GetBufferDeviceAddress)(device, &address),
      .usage = usage,
   };
}

/* The attachment under test comes first. For RESOLVE, the multisampled one that
 * is resolved to it is the second. With "more", another one of more_kind() is,
 * which has been in its layout from the start. */
static VkRenderPass
create_render_pass(enum kind kind, VkAttachmentLoadOp load,
                   VkImageLayout initial_layout, bool more,
                   VkAttachmentLoadOp more_load,
                   VkPipelineStageFlags src_stages,
                   VkPipelineStageFlags dst_stages)
{
   const VkImageLayout layout = kinds[kind].layout;
   const bool zs = kind == DEPTH || kind == STENCIL;
   const enum kind second = more ? more_kind(kind) : COLOR;
   const VkAttachmentDescription2 atts[] = {
      {
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2,
         .format = kinds[kind].format,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = load,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .stencilLoadOp = load,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE,
         .initialLayout = initial_layout,
         .finalLayout = layout,
      },
      {
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2,
         .format = kinds[second].format,
         .samples = more ? VK_SAMPLE_COUNT_1_BIT : VK_SAMPLE_COUNT_4_BIT,
         .loadOp = more ? more_load : VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = more ? VK_ATTACHMENT_STORE_OP_STORE
                         : VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .initialLayout =
            more ? kinds[second].layout : VK_IMAGE_LAYOUT_UNDEFINED,
         .finalLayout = kinds[second].layout,
      },
   };
   const VkAttachmentReference2 refs[] = {
      {
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2,
         .attachment = 0,
         .layout = layout,
         .aspectMask = kinds[kind].aspect,
      },
      {
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2,
         .attachment = 1,
         .layout = kinds[second].layout,
         .aspectMask = kinds[second].aspect,
      },
   };
   const VkSubpassDescription2 subpass = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2,
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = zs && !more ? 0 : 1,
      .pColorAttachments = zs || kind == RESOLVE ? &refs[1] : &refs[0],
      .pResolveAttachments = kind == RESOLVE ? &refs[0] : NULL,
      .pDepthStencilAttachment = zs     ? &refs[0]
                                 : more ? &refs[1]
                                        : NULL,
   };
   const VkPipelineStageFlags color_output =
      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
   const VkPipelineStageFlags fragment_tests =
      VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
   const VkSubpassDependency2 dep = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2,
      .srcSubpass = VK_SUBPASS_EXTERNAL,
      .dstSubpass = 0,
      .srcStageMask = src_stages,
      .dstStageMask = dst_stages,
      .srcAccessMask = src_stages & color_output
                          ? VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                          : VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .dstAccessMask =
         (dst_stages & color_output ? VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                                    : 0) |
         (dst_stages & fragment_tests
             ? VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                  VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
             : 0) |
         (dst_stages & VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
             ? VK_ACCESS_SHADER_READ_BIT
             : 0),
   };
   const VkRenderPassCreateInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2,
      .attachmentCount = more || kind == RESOLVE ? 2 : 1,
      .pAttachments = atts,
      .subpassCount = 1,
      .pSubpasses = &subpass,
      .dependencyCount = 1,
      .pDependencies = &dep,
   };
   VkRenderPass rp;
   CHECK(PROC(CreateRenderPass2)(device, &info, NULL, &rp) == VK_SUCCESS);
   return rp;
}

static VkFramebuffer
create_framebuffer(VkRenderPass pass, const struct target *first,
                   const struct target *second)
{
   const VkImageView views[] = {first->view,
                                second ? second->view : VK_NULL_HANDLE};
   const VkFramebufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = pass,
      .attachmentCount = second ? 2 : 1,
      .pAttachments = views,
      .width = SIZE,
      .height = SIZE,
      .layers = 1,
   };
   VkFramebuffer fb;
   CHECK(PROC(CreateFramebuffer)(device, &info, NULL, &fb) == VK_SUCCESS);
   return fb;
}

static void
create_objects(enum kind kind, VkSampler sampler, VkShaderModule vs,
               VkShaderModule fs)
{
   struct target *w = &objects[kind].w, *y = &objects[kind].y;
   *w = create_target_apart(kind, &source);
   *y = create_target_apart(kind, w);
   if (kind == RESOLVE)
      objects[kind].multisampled = create_target(kind, VK_SAMPLE_COUNT_4_BIT);
   if (kind != DEPTH)
      w_sets[kind] = create_set(KNOWN, sampler, w);

   const VkImageLayout layout = kinds[kind].layout;
   const VkImageLayout initial_layouts[NUM_TRANSITIONS] = {
      [CLEAR] = VK_IMAGE_LAYOUT_GENERAL,
      [CLEAR_UNDEFINED] = VK_IMAGE_LAYOUT_UNDEFINED,
      [LOAD] = VK_IMAGE_LAYOUT_GENERAL,
      [BARRIER] = layout,
      [NO_TRANSITION] = layout,
   };
   const VkPipelineStageFlags color_output =
      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
   const VkAttachmentLoadOp dont_care = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
   for (enum transition i = 0; i < NUM_TRANSITIONS; ++i) {
      objects[kind].passes[i] = create_render_pass(
         kind,
         i == LOAD ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR,
         initial_layouts[i], false, dont_care, color_output, color_output);
   }
   for (unsigned i = 0; i < 2; ++i) {
      objects[kind].framebuffers[i] = create_framebuffer(
         objects[kind].passes[0], i ? y : w,
         kind == RESOLVE ? &objects[kind].multisampled : NULL);
   }
   const bool zs = kind == DEPTH || kind == STENCIL;
   objects[kind].pipeline =
      create_pipeline(vs, zs ? VK_NULL_HANDLE : fs, binds[KNOWN].layout, kind,
                      !zs, objects[kind].passes[0]);
   if (kind == RESOLVE)
      return;

   objects[kind].load =
      create_render_pass(kind, VK_ATTACHMENT_LOAD_OP_LOAD, layout, false,
                         dont_care, color_output, color_output);
   objects[kind].load_with_more =
      create_render_pass(kind, VK_ATTACHMENT_LOAD_OP_LOAD, layout, true,
                         dont_care, color_output, color_output);
   objects[kind].more = create_target(more_kind(kind), VK_SAMPLE_COUNT_1_BIT);
   for (unsigned i = 0; i < 2; ++i) {
      objects[kind].framebuffers_with_more[i] = create_framebuffer(
         objects[kind].load_with_more, i ? y : w, &objects[kind].more);
   }
   objects[kind].pipeline_with_more = create_pipeline(
      vs, fs, binds[KNOWN].layout, kind, true, objects[kind].load_with_more);
}

/* An image to clear, in the memory of an image that cannot be an attachment or
 * of a buffer. None of them says that it may share its memory. The driver
 * remembers that it did, so that each needs an image of its own. */
static void
create_shared(enum cleared i, VkSampler sampler)
{
   struct target *t = &cleared[i].target, *image = &cleared[i].shared_image;
   const bool linear = i == CLEAR_LINEAR_SHARED_WITH_BUFFER ||
                       i == CLEAR_LINEAR_SHARED_WITH_IMAGE;
   const bool with_image = i == CLEAR_SHARED_WITH_IMAGE ||
                           i == CLEAR_LINEAR_SHARED_WITH_IMAGE;
   const VkExternalMemoryHandleTypeFlags handles =
      i == CLEAR_EXTERNAL_SHARED_WITH_BUFFER
         ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
         : 0;
   t->image = create_image_ex(
      COLOR, VK_SAMPLE_COUNT_1_BIT,
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      linear ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL, handles);
   VkMemoryRequirements req, shared_req;
   PROC(GetImageMemoryRequirements)(device, t->image, &req);
   if (with_image) {
      image->image = create_image(
         COLOR, VK_SAMPLE_COUNT_1_BIT,
         VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, 0);
      PROC(GetImageMemoryRequirements)(device, image->image, &shared_req);
   } else {
      const VkExternalMemoryBufferCreateInfo ext_buf = {
         .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
         .handleTypes = handles,
      };
      const VkBufferCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .pNext = handles ? &ext_buf : NULL,
         .size = SIZE * SIZE * sizeof(uint32_t),
         .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
      };
      CHECK(PROC(CreateBuffer)(device, &info, NULL,
                               &cleared[i].shared_buffer) == VK_SUCCESS);
      PROC(GetBufferMemoryRequirements)(device, cleared[i].shared_buffer,
                                        &shared_req);
   }

   t->memory = allocate(MAX2(req.size, shared_req.size),
                        req.memoryTypeBits & shared_req.memoryTypeBits,
                        handles);
   t->view = bind_and_view(COLOR, t->image, t->memory);
   if (with_image) {
      image->view = bind_and_view(COLOR, image->image, t->memory);
      cleared[i].set = create_set(KNOWN, sampler, image);
   } else {
      CHECK(PROC(BindBufferMemory)(device, cleared[i].shared_buffer, t->memory,
                                   0) == VK_SUCCESS);
      cleared[i].set = create_buffer_set(cleared[i].shared_buffer);
   }
}

static void
create_added_color_objects(VkSampler sampler, VkShaderModule vs,
                           VkShaderModule fs, VkShaderModule discard_fs,
                           VkShaderModule buffer_discard_fs)
{
   cleared[CLEAR_W].target = objects[COLOR].w;
   cleared[CLEAR_W].set = w_sets[COLOR];
   cleared[CLEAR_EXTERNAL].target =
      create_target_with_handles(COLOR, VK_SAMPLE_COUNT_1_BIT,
                                 VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT);
   cleared[CLEAR_EXTERNAL].set =
      create_set(KNOWN, sampler, &cleared[CLEAR_EXTERNAL].target);
   create_shared(CLEAR_SHARED_WITH_IMAGE, sampler);
   create_shared(CLEAR_SHARED_WITH_BUFFER, sampler);
   create_shared(CLEAR_LINEAR_SHARED_WITH_BUFFER, sampler);
   create_shared(CLEAR_LINEAR_SHARED_WITH_IMAGE, sampler);
   create_shared(CLEAR_EXTERNAL_SHARED_WITH_BUFFER, sampler);
   {
      struct target *sc = &cleared[CLEAR_SWAPCHAIN].target;
      sc->image = create_image(
         COLOR, VK_SAMPLE_COUNT_1_BIT,
         VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0);
      hk_image_from_handle(sc->image)->swapchain_memory = true;
      VkMemoryRequirements sc_req;
      PROC(GetImageMemoryRequirements)(device, sc->image, &sc_req);
      sc->memory = allocate(sc_req.size, sc_req.memoryTypeBits, 0);
      sc->view = bind_and_view(COLOR, sc->image, sc->memory);
   }
   cleared[CLEAR_SWAPCHAIN].set =
      create_set(KNOWN, sampler, &cleared[CLEAR_SWAPCHAIN].target);
   for (enum cleared i = 0; i < NUM_CLEARED; ++i) {
      cleared[i].framebuffer =
         create_framebuffer(objects[COLOR].load_with_more, &cleared[i].target,
                            &objects[COLOR].more);
   }

   const VkRenderPass depth_only_pass = objects[DEPTH].passes[NO_TRANSITION];
   depth_only_framebuffer =
      create_framebuffer(depth_only_pass, &objects[COLOR].more, NULL);
   for (enum reads i = 0; i < NUM_READS; ++i) {
      if (i == BUFFER && !descriptor_buffer.supported)
         continue;
      const VkPipelineLayout layout = binds[i].layout;
      depth_only_pipelines[i][false] = create_pipeline(
         vs, VK_NULL_HANDLE, layout, DEPTH, false, depth_only_pass);
      depth_only_pipelines[i][true] =
         create_pipeline(vs, discard_fs, layout, DEPTH, false, depth_only_pass);
      add_color_pipelines[i] = create_pipeline(vs, fs, layout, COLOR, true,
                                               objects[COLOR].load_with_more);
   }
   depth_only_buffer_pipeline =
      create_pipeline(vs, buffer_discard_fs, binds[KNOWN].layout, DEPTH, false,
                      depth_only_pass);

   const VkPipelineStageFlags fragment_shader =
      VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
   const VkPipelineStageFlags early_tests =
      VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
   const VkPipelineStageFlags late_tests =
      VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
   const VkPipelineStageFlags color_output =
      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
   for (enum added_by i = 0; i < NUM_ADDED_BY; ++i) {
      add_color_passes[i] = create_render_pass(
         COLOR, VK_ATTACHMENT_LOAD_OP_CLEAR,
         i == FROM_GENERAL     ? VK_IMAGE_LAYOUT_GENERAL
         : i == FROM_COLOR_ATT ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                               : VK_IMAGE_LAYOUT_UNDEFINED,
         true, VK_ATTACHMENT_LOAD_OP_LOAD,
         i == AFTER_DEPTH ? late_tests
                          : fragment_shader | early_tests | late_tests,
         i == AFTER_DEPTH ? fragment_shader | early_tests | color_output
                          : color_output | early_tests | late_tests);
   }
}

static unsigned
count_streams_of_type(const struct hk_cmd_buffer *cmd, enum hk_cs_type type)
{
   unsigned n = 0;
   list_for_each_entry(const struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == type)
         n++;
   }
   return n;
}

static VkPipeline
create_dynamic_pipeline(VkShaderModule vs, VkShaderModule fs,
                        VkPipelineLayout layout, VkFormat color_fmt,
                        VkFormat depth_fmt, VkFormat stencil_fmt)
{
   const VkPipelineShaderStageCreateInfo stages[] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vs,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = fs,
         .pName = "main",
      },
   };
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkViewport viewport = {.width = SIZE, .height = SIZE, .maxDepth = 1};
   const VkRect2D scissor = {.extent = {SIZE, SIZE}};
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &viewport,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .lineWidth = 1,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkStencilOpState replace = {
      .failOp = VK_STENCIL_OP_REPLACE,
      .passOp = VK_STENCIL_OP_REPLACE,
      .depthFailOp = VK_STENCIL_OP_REPLACE,
      .compareOp = VK_COMPARE_OP_ALWAYS,
      .compareMask = 0xff,
      .writeMask = 0xff,
      .reference = 1,
   };
   const VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = depth_fmt != VK_FORMAT_UNDEFINED,
      .depthWriteEnable = depth_fmt != VK_FORMAT_UNDEFINED,
      .depthCompareOp = VK_COMPARE_OP_ALWAYS,
      .stencilTestEnable = stencil_fmt != VK_FORMAT_UNDEFINED,
      .front = replace,
      .back = replace,
   };
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = color_fmt != VK_FORMAT_UNDEFINED ? 1 : 0,
      .pAttachments = &blend,
   };
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = color_fmt != VK_FORMAT_UNDEFINED ? 1 : 0,
      .pColorAttachmentFormats =
         color_fmt != VK_FORMAT_UNDEFINED ? &color_fmt : NULL,
      .depthAttachmentFormat = depth_fmt,
      .stencilAttachmentFormat = stencil_fmt,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = fs ? 2 : 1,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pDepthStencilState = &ds,
      .pColorBlendState = &cb,
      .layout = layout,
   };
   VkPipeline pipeline;
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                       &pipeline) == VK_SUCCESS);
   return pipeline;
}

static VkDescriptorSet
create_view_set(enum reads r, VkSampler sampler, VkImageView view)
{
   const VkDescriptorSetAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = binds[r].pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &binds[r].set_layout,
   };
   VkDescriptorSet set;
   CHECK(PROC(AllocateDescriptorSets)(device, &alloc, &set) == VK_SUCCESS);
   const VkDescriptorImageInfo image_info = {
      .sampler = sampler,
      .imageView = view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = &image_info,
   };
   PROC(UpdateDescriptorSets)(device, 1, &write, 0, NULL);
   return set;
}

static void
check_lazy_general_clear_and_carried_zs(VkCommandPool pool, VkSampler sampler,
                                        VkShaderModule vs, VkShaderModule fs)
{
   const bool agx2 = agx_chip_is_agx2(dev->dev.chip);

   /* Allocate TRANSFER_DST-capable color and depth targets for
    * vkCmdClear*Image() tests. */
   struct target c_rt = {
      .image = create_image(COLOR, VK_SAMPLE_COUNT_1_BIT,
                            VK_IMAGE_USAGE_SAMPLED_BIT |
                               VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                            0),
   };
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, c_rt.image, &req);
   c_rt.memory = allocate(req.size, req.memoryTypeBits, 0);
   c_rt.view = bind_and_view(COLOR, c_rt.image, c_rt.memory);

   struct target z_rt = {
      .image = create_image(DEPTH, VK_SAMPLE_COUNT_1_BIT,
                            VK_IMAGE_USAGE_SAMPLED_BIT |
                               VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                               VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                            0),
   };
   PROC(GetImageMemoryRequirements)(device, z_rt.image, &req);
   z_rt.memory = allocate(req.size, req.memoryTypeBits, 0);
   z_rt.view = bind_and_view(DEPTH, z_rt.image, z_rt.memory);

   /* Ensure other's bloom does not accidentally collide with z_rt or c_rt. */
   struct target discarded[64];
   unsigned ndiscarded = 0;
   struct target safe_src = create_target(COLOR, VK_SAMPLE_COUNT_1_BIT);
   while ((bloom(&safe_src) == bloom(&z_rt) ||
           bloom(&safe_src) == bloom(&c_rt)) &&
          ndiscarded < ARRAY_SIZE(discarded)) {
      discarded[ndiscarded++] = safe_src;
      safe_src = create_target(COLOR, VK_SAMPLE_COUNT_1_BIT);
   }
   for (unsigned i = 0; i < ndiscarded; ++i)
      destroy_target(&discarded[i]);
   CHECK(bloom(&safe_src) != bloom(&z_rt) && bloom(&safe_src) != bloom(&c_rt));
   VkDescriptorSet safe_set = create_view_set(KNOWN, sampler, safe_src.view);
   VkDescriptorSet z_set = create_view_set(KNOWN, sampler, z_rt.view);
   VkDescriptorSet c_set = create_view_set(KNOWN, sampler, c_rt.view);
   VkDescriptorSet uab_set =
      create_view_set(UNKNOWN, sampler, safe_src.view);

   /* Small unrelated buffer for pre-clear fill isolation test. */
   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 4096,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VkBuffer buf;
   CHECK(PROC(CreateBuffer)(device, &bci, NULL, &buf) == VK_SUCCESS);
   PROC(GetBufferMemoryRequirements)(device, buf, &req);
   VkDeviceMemory buf_mem = allocate(req.size, req.memoryTypeBits, 0);
   CHECK(PROC(BindBufferMemory)(device, buf, buf_mem, 0) == VK_SUCCESS);

   VkPipeline dyn_color_z = create_dynamic_pipeline(
      vs, fs, binds[KNOWN].layout, COLOR_FORMAT, VK_FORMAT_D32_SFLOAT,
      VK_FORMAT_UNDEFINED);
   VkPipeline dyn_color_only = create_dynamic_pipeline(
      vs, fs, binds[KNOWN].layout, COLOR_FORMAT, VK_FORMAT_UNDEFINED,
      VK_FORMAT_UNDEFINED);
   VkPipeline dyn_color_uab = create_dynamic_pipeline(
      vs, fs, binds[UNKNOWN].layout, COLOR_FORMAT,
      VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED);
   VkPipeline dyn_color_zs = create_dynamic_pipeline(
      vs, fs, binds[KNOWN].layout, COLOR_FORMAT, VK_FORMAT_D32_SFLOAT_S8_UINT,
      VK_FORMAT_D32_SFLOAT_S8_UINT);

   /* --- Part 1: Lazy elision of vkCmdClear*Image under GENERAL --- */

   /* 1A. vkCmdClearDepthStencilImage(z32f) + barrier(GENERAL->GENERAL,
    * non-att dst) + BeginRendering(GENERAL, LOAD/STORE) + draw not sampling
    * z32f: lazy CDM fill is dropped cleanly on AGX3. */
   {
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const VkClearDepthStencilValue zval = {.depth = 1.0f};
      const VkImageSubresourceRange zrange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1,
                                              0, 1};
      PROC(CmdClearDepthStencilImage)(cb, z_rt.image, VK_IMAGE_LAYOUT_GENERAL,
                                      &zval, 1, &zrange);
      image_barrier(cb, &z_rt, VK_IMAGE_ASPECT_DEPTH_BIT,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
      const VkRenderingAttachmentInfo catt = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = c_rt.view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingAttachmentInfo zatt = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = z_rt.view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rp = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &catt,
         .pDepthAttachment = &zatt,
      };
      PROC(CmdBeginRendering)(cb, &rp);
      draw(cb, dyn_color_z, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);
      if (!agx2) {
         CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 0);
         struct hk_cs *v = last_render(cmd);
         CHECK(v != NULL);
         agx_unpack(NULL, &v->cr.zls_control, ZLS_CONTROL, zc);
         CHECK(zc.z_store && !zc.z_load && v->cr.process_empty_tiles);
      }
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      printf("ok   lazy GENERAL vkCmdClearDepthStencilImage dropped\n");
   }

   /* 1B. Negative: same sequence, but draw samples z_rt via descriptor set ->
    * lazy CDM fill MUST stay before the render pass. */
   {
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const VkClearDepthStencilValue zval = {.depth = 1.0f};
      const VkImageSubresourceRange zrange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1,
                                              0, 1};
      PROC(CmdClearDepthStencilImage)(cb, z_rt.image, VK_IMAGE_LAYOUT_GENERAL,
                                      &zval, 1, &zrange);
      image_barrier(cb, &z_rt, VK_IMAGE_ASPECT_DEPTH_BIT,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
      const VkRenderingAttachmentInfo catt = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = c_rt.view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingAttachmentInfo zatt = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = z_rt.view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rp = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &catt,
         .pDepthAttachment = &zatt,
      };
      PROC(CmdBeginRendering)(cb, &rp);
      draw(cb, dyn_color_z, KNOWN, z_set);
      PROC(CmdEndRendering)(cb);
      const bool z_render_clear =
         agx_chip_raw_metadata_writes_stale(dev->dev.chip) &&
         ail_is_level_logically_compressed(
            &hk_image_from_handle(z_rt.image)->planes[0].layout, 0);
      if (z_render_clear)
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) >= 2);
      else
         CHECK(count_streams_of_type(cmd, HK_CS_CDM) >= 1);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      printf("ok   lazy GENERAL vkCmdClearDepthStencilImage kept when sampled\n");
   }

   /* 1C. Isolation from earlier compute stream: vkCmdFillBuffer opens a CDM
    * stream before vkCmdClearDepthStencilImage(z_rt); dropping the lazy clear
    * must preserve the buffer fill CDM stream intact. */
   {
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      PROC(CmdFillBuffer)(cb, buf, 0, 256, 0x12345678u);
      const VkClearDepthStencilValue zval = {.depth = 1.0f};
      const VkImageSubresourceRange zrange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1,
                                              0, 1};
      PROC(CmdClearDepthStencilImage)(cb, z_rt.image, VK_IMAGE_LAYOUT_GENERAL,
                                      &zval, 1, &zrange);
      image_barrier(cb, &z_rt, VK_IMAGE_ASPECT_DEPTH_BIT,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
      const VkRenderingAttachmentInfo catt = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = c_rt.view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingAttachmentInfo zatt = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = z_rt.view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rp = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &catt,
         .pDepthAttachment = &zatt,
      };
      PROC(CmdBeginRendering)(cb, &rp);
      draw(cb, dyn_color_z, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);
      if (!agx2)
         CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 1);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      printf("ok   lazy GENERAL clear isolated from prior buffer fill CDM\n");
   }

   /* 1D. vkCmdClearColorImage(c_rt) overwritten by LOAD_OP_CLEAR under GENERAL
    * is dropped cleanly when not sampled (and kept when sampled). */
   for (unsigned sampled = 0; sampled < 2; ++sampled) {
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const VkClearColorValue cval = {.uint32 = {1, 2, 3, 4}};
      const VkImageSubresourceRange crange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1,
                                              0, 1};
      PROC(CmdClearColorImage)(cb, c_rt.image, VK_IMAGE_LAYOUT_GENERAL, &cval,
                               1, &crange);
      image_barrier(cb, &c_rt, VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
      const VkRenderingAttachmentInfo catt = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = c_rt.view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = {.color = {.uint32 = {9, 9, 9, 9}}},
      };
      const VkRenderingInfo rp = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &catt,
      };
      PROC(CmdBeginRendering)(cb, &rp);
      draw(cb, dyn_color_only, KNOWN, sampled ? c_set : safe_set);
      PROC(CmdEndRendering)(cb);
      if (!agx2) {
         const bool c_render_clear =
            agx_chip_raw_metadata_writes_stale(dev->dev.chip) &&
            ail_is_level_logically_compressed(
               &hk_image_from_handle(c_rt.image)->planes[0].layout, 0);
         if (sampled) {
            if (c_render_clear)
               CHECK(count_streams_of_type(cmd, HK_CS_VDM) >= 2);
            else
               CHECK(count_streams_of_type(cmd, HK_CS_CDM) >= 1);
         } else {
            CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 0);
            if (c_render_clear)
               CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 1);
         }
      }
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }
   printf("ok   lazy GENERAL vkCmdClearColorImage overwrite drop/keep\n");

   /* --- Part 2: Multi-pass pending_z_store carry with per-plane D32S8 --- */
   VkImage ds_image = VK_NULL_HANDLE;
   VkDeviceMemory ds_mem = VK_NULL_HANDLE;
   for (unsigned attempt = 0; attempt < 16; ++attempt) {
      const VkImageCreateInfo ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
         .extent = {SIZE, SIZE, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                  VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      };
      VkImage img;
      CHECK(PROC(CreateImage)(device, &ici, NULL, &img) == VK_SUCCESS);
      PROC(GetImageMemoryRequirements)(device, img, &req);
      VkDeviceMemory mem = allocate(req.size, req.memoryTypeBits, 0);
      CHECK(PROC(BindImageMemory)(device, img, mem, 0) == VK_SUCCESS);
      const struct hk_image *hki = hk_image_from_handle(img);
      const uint64_t db = hk_sync_image_bloom(hki->planes[0].addr);
      const uint64_t sb = hk_sync_image_bloom(hki->planes[1].addr);
      if (db != sb && db != bloom(&safe_src) && sb != bloom(&safe_src)) {
         ds_image = img;
         ds_mem = mem;
         break;
      }
      PROC(DestroyImage)(device, img, NULL);
      PROC(FreeMemory)(device, mem, NULL);
   }
   CHECK(ds_image != VK_NULL_HANDLE);

   VkImageView ds_att_view, ds_depth_view, ds_stencil_view;
   {
      VkImageViewCreateInfo ivci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = ds_image,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
         .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT |
                                 VK_IMAGE_ASPECT_STENCIL_BIT,
                              0, 1, 0, 1},
      };
      CHECK(PROC(CreateImageView)(device, &ivci, NULL, &ds_att_view) ==
            VK_SUCCESS);
      ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
      CHECK(PROC(CreateImageView)(device, &ivci, NULL, &ds_depth_view) ==
            VK_SUCCESS);
      ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
      CHECK(PROC(CreateImageView)(device, &ivci, NULL, &ds_stencil_view) ==
            VK_SUCCESS);
   }
   VkDescriptorSet ds_depth_set = create_view_set(KNOWN, sampler, ds_depth_view);
   VkDescriptorSet ds_stencil_set =
      create_view_set(KNOWN, sampler, ds_stencil_view);

   /* 2A..2F: Pass 1 stores D32S8 -> disjoint color-only passes (varying what
    * they sample / barrier / alias_gen) -> Pass 3 clears D32S8 full-area. */
   enum carry_case {
      CARRY_DEPTH_SAMPLE_STENCIL_DEAD,
      CARRY_BOTH_STORED_DEPTH_SAMPLED_NARROW_STENCIL,
      CARRY_STENCIL_SAMPLED_KEEP,
      CARRY_UAB_KEEP,
      CARRY_HOST_BARRIER_KEEP,
      CARRY_ALIAS_GEN_BUMP_KEEP,
      CARRY_CASE_COUNT,
   };
   for (enum carry_case c = 0; c < CARRY_CASE_COUNT; ++c) {
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);

      const bool store_z =
         (c == CARRY_BOTH_STORED_DEPTH_SAMPLED_NARROW_STENCIL);
      const VkRenderingAttachmentInfo p1_c = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = c_rt.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingAttachmentInfo p1_z = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = ds_att_view,
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp =
            store_z ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = store_z ? VK_ATTACHMENT_STORE_OP_STORE
                            : VK_ATTACHMENT_STORE_OP_DONT_CARE,
      };
      const VkRenderingAttachmentInfo p1_s = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = ds_att_view,
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo p1 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &p1_c,
         .pDepthAttachment = &p1_z,
         .pStencilAttachment = &p1_s,
      };
      PROC(CmdBeginRendering)(cb, &p1);
      const bool zls_precise = cmd->state.gfx.render.zls_precise;
      CHECK(zls_precise == hk_dev_has_zls_precise(&dev->dev));
      const bool can_carry_zls = zls_precise && hk_sync_image_class(cmd);
      draw(cb, dyn_color_zs, KNOWN, safe_set);
      struct hk_cs *p1_cs = cmd->current_cs.gfx;
      CHECK(p1_cs != NULL);
      PROC(CmdEndRendering)(cb);

      /* Transition D32S8 to READ_ONLY + non-host memory barrier before
       * intervening color-only post-processing passes. */
      const VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkImageMemoryBarrier2 ib_ro = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
         .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = ds_image,
         .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT |
                                 VK_IMAGE_ASPECT_STENCIL_BIT,
                              0, 1, 0, 1},
      };
      const VkDependencyInfo dep_ro = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ib_ro,
      };
      PROC(CmdPipelineBarrier2)(cb, &dep_ro);

      /* Two disjoint color-only passes; second one exercises the case's
       * descriptor/barrier behavior. */
      const VkRenderingAttachmentInfo p2_c = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = other.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo p2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &p2_c,
      };
      PROC(CmdBeginRendering)(cb, &p2);
      draw(cb, dyn_color_only, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);

      PROC(CmdBeginRendering)(cb, &p2);
      if (c == CARRY_STENCIL_SAMPLED_KEEP)
         draw(cb, dyn_color_only, KNOWN, ds_stencil_set);
      else if (c == CARRY_UAB_KEEP)
         draw(cb, dyn_color_uab, UNKNOWN, uab_set);
      else
         draw(cb, dyn_color_only, KNOWN, ds_depth_set);
      PROC(CmdEndRendering)(cb);

      if (c == CARRY_HOST_BARRIER_KEEP) {
         const VkMemoryBarrier2 hmb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
            .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
         };
         const VkDependencyInfo hdep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &hmb,
         };
         PROC(CmdPipelineBarrier2)(cb, &hdep);
      } else if (c == CARRY_ALIAS_GEN_BUMP_KEEP) {
         __atomic_fetch_add(&dev->image_va_alias_gen, 1, __ATOMIC_SEQ_CST);
      }

      const VkImageMemoryBarrier2 ib_att = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
         .dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = ds_image,
         .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT |
                                 VK_IMAGE_ASPECT_STENCIL_BIT,
                              0, 1, 0, 1},
      };
      const VkDependencyInfo dep_att = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ib_att,
      };
      PROC(CmdPipelineBarrier2)(cb, &dep_att);

      /* Final pass clears both depth and stencil full-area. */
      const VkRenderingAttachmentInfo p3_z = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = ds_att_view,
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingAttachmentInfo p3_s = p3_z;
      const VkRenderingInfo p3 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .pDepthAttachment = &p3_z,
         .pStencilAttachment = &p3_s,
      };
      PROC(CmdBeginRendering)(cb, &p3);
      PROC(CmdEndRendering)(cb);

      agx_unpack(NULL, &p1_cs->cr.zls_control, ZLS_CONTROL, zc);
      if (can_carry_zls) {
         if (c == CARRY_DEPTH_SAMPLE_STENCIL_DEAD) {
            CHECK(!zc.s_store);
         } else if (c == CARRY_BOTH_STORED_DEPTH_SAMPLED_NARROW_STENCIL) {
            CHECK(zc.z_store && !zc.s_store);
         } else {
            CHECK(zc.s_store);
         }
      } else {
         CHECK(zc.s_store);
      }

      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }
   printf("ok   carried pending_z_store per-plane D32S8 cases\n");

   PROC(DestroyImageView)(device, ds_att_view, NULL);
   PROC(DestroyImageView)(device, ds_depth_view, NULL);
   PROC(DestroyImageView)(device, ds_stencil_view, NULL);
   PROC(DestroyImage)(device, ds_image, NULL);
   PROC(FreeMemory)(device, ds_mem, NULL);
   PROC(DestroyPipeline)(device, dyn_color_z, NULL);
   PROC(DestroyPipeline)(device, dyn_color_only, NULL);
   PROC(DestroyPipeline)(device, dyn_color_uab, NULL);
   PROC(DestroyPipeline)(device, dyn_color_zs, NULL);
   PROC(DestroyBuffer)(device, buf, NULL);
   PROC(FreeMemory)(device, buf_mem, NULL);
   destroy_target(&safe_src);
   destroy_target(&z_rt);
   destroy_target(&c_rt);
}

static struct target
create_custom_target(VkFormat format, VkImageAspectFlags aspect,
                     uint32_t width, uint32_t height, VkImageUsageFlags usage)
{
   const VkImageCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {width, height, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
   };
   struct target t = {0};
   CHECK(PROC(CreateImage)(device, &ici, NULL, &t.image) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, t.image, &req);
   t.memory = allocate(req.size, req.memoryTypeBits, 0);
   CHECK(PROC(BindImageMemory)(device, t.image, t.memory, 0) == VK_SUCCESS);
   const VkImageViewCreateInfo ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = t.image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {aspect, 0, 1, 0, 1},
   };
   CHECK(PROC(CreateImageView)(device, &ivci, NULL, &t.view) == VK_SUCCESS);
   return t;
}

static void
record_empty_color_clear(VkCommandBuffer cb, const struct target *t,
                         uint32_t width, uint32_t height, float r)
{
   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = t->view,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue = {.color = {.float32 = {r, 0.25f, 0.5f, 1.0f}}},
   };
   const VkRenderingInfo rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.extent = {width, height}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   PROC(CmdBeginRendering)(cb, &rp);
   PROC(CmdEndRendering)(cb);
}

static void
check_coalesce_empty_clear_vdms(VkCommandPool pool)
{
   struct target rts[4];
   for (unsigned i = 0; i < ARRAY_SIZE(rts); ++i) {
      rts[i] = create_custom_target(
         VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, SIZE, SIZE,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
   }
   struct target small_rt = create_custom_target(
      VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, SIZE / 2, SIZE / 2,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
   struct target ds = create_custom_target(
      VK_FORMAT_D32_SFLOAT_S8_UINT,
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, SIZE, SIZE,
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
   struct target uncomp = create_custom_target(
      VK_FORMAT_R32_UINT, VK_IMAGE_ASPECT_COLOR_BIT, SIZE, SIZE,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT);

   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 4096,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VkBuffer buf = VK_NULL_HANDLE;
   CHECK(PROC(CreateBuffer)(device, &bci, NULL, &buf) == VK_SUCCESS);
   VkMemoryRequirements breq;
   PROC(GetBufferMemoryRequirements)(device, buf, &breq);
   VkDeviceMemory buf_mem = allocate(breq.size, breq.memoryTypeBits, 0);
   CHECK(PROC(BindBufferMemory)(device, buf, buf_mem, 0) == VK_SUCCESS);

   const bool stale = agx_chip_raw_metadata_writes_stale(dev->dev.chip);
   const bool color_comp = ail_is_level_logically_compressed(
      &hk_image_from_handle(rts[0].image)->planes[0].layout, 0);
   const bool small_comp = ail_is_level_logically_compressed(
      &hk_image_from_handle(small_rt.image)->planes[0].layout, 0);
   const bool ds_comp = ail_is_level_logically_compressed(
      &hk_image_from_handle(ds.image)->planes[0].layout, 0);
   const bool uncomp_comp = ail_is_level_logically_compressed(
      &hk_image_from_handle(uncomp.image)->planes[0].layout, 0);

   /* A. 4x compressed colour + 1x compressed D32S8 single-attachment empty
    * clear passes coalesce into 1 multi-attachment VDM at EndCommandBuffer. */
   {
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      for (unsigned i = 0; i < ARRAY_SIZE(rts); ++i)
         record_empty_color_clear(cb, &rts[i], SIZE, SIZE, 0.1f * (float)(i + 1));
      const VkRenderingAttachmentInfo ds_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = ds.view,
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = {.depthStencil = {.depth = 1.0f, .stencil = 7}},
      };
      const VkRenderingInfo ds_rp = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .pDepthAttachment = &ds_att,
         .pStencilAttachment = &ds_att,
      };
      PROC(CmdBeginRendering)(cb, &ds_rp);
      PROC(CmdEndRendering)(cb);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      if (stale && color_comp && ds_comp) {
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 1);
         CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 0);
         struct hk_cs *v = last_render(cmd);
         CHECK(v && v->cr.process_empty_tiles && v->tib.nr_samples == 1);
         agx_unpack(NULL, &v->cr.zls_control, ZLS_CONTROL, zc);
         CHECK(zc.z_store && zc.s_store);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      printf("ok   coalesce 4x color + D32S8 empty clear VDMs\n");
   }

   /* B. Leading smaller-extent singleton stays untouched while trailing
    * matching-extent colour clears coalesce into 1 VDM (4 -> 2 VDMs). */
   {
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      record_empty_color_clear(cb, &small_rt, SIZE / 2, SIZE / 2, 0.2f);
      for (unsigned i = 0; i < 3; ++i)
         record_empty_color_clear(cb, &rts[i], SIZE, SIZE, 0.3f * (float)(i + 1));
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      if (stale && color_comp && small_comp) {
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 2);
         CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 0);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      printf("ok   coalesce trailing extent clears with leading singleton\n");
   }

   /* C. Mixed compressed + uncompressed flush: uncompressed VDM drops to a
    * compute fill while compressed VDMs coalesce into 1 VDM. */
   {
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      record_empty_color_clear(cb, &rts[0], SIZE, SIZE, 0.4f);
      record_empty_color_clear(cb, &rts[1], SIZE, SIZE, 0.5f);
      record_empty_color_clear(cb, &uncomp, SIZE, SIZE, 0.6f);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      if (stale && color_comp && !uncomp_comp) {
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 1);
         CHECK(count_streams_of_type(cmd, HK_CS_CDM) >= 1);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      printf("ok   coalesce mixed compressed + uncompressed empty clear VDMs\n");
   }

   /* D. Barrier preservation: prior draw B -> barrier -> 3x compressed empty
    * clears -> flushing GFX-to-TRANSFER|HOST barrier (coalesces clears into C)
    * -> FillBuffer F. Verify B -> C and C -> F dependencies stay intact.
    * Include HOST_READ so hk_deferred_clear_barrier_flushes() commits the
    * deferred clears at the barrier instead of holding them across the
    * VA-disjoint FillBuffer for lazy render-pass absorption. */
   {
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      begin_render(cb, &other, VK_IMAGE_LAYOUT_GENERAL);
      draw(cb, binds[KNOWN].pipeline, KNOWN, source_sets[KNOWN]);
      PROC(CmdEndRendering)(cb);
      struct hk_cs *b = last_render(cmd);
      CHECK(b != NULL);

      const VkMemoryBarrier2 gfx_bar = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         .dstAccessMask =
            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
      };
      PROC(CmdPipelineBarrier2)(cb,
                                &(VkDependencyInfo){
                                   .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                   .memoryBarrierCount = 1,
                                   .pMemoryBarriers = &gfx_bar,
                                });
      for (unsigned i = 0; i < 3; ++i)
         record_empty_color_clear(cb, &rts[i], SIZE, SIZE, 0.7f);

      const VkMemoryBarrier2 to_xfer = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask =
            VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
         .dstAccessMask =
            VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT,
      };
      PROC(CmdPipelineBarrier2)(cb,
                                &(VkDependencyInfo){
                                   .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                   .memoryBarrierCount = 1,
                                   .pMemoryBarriers = &to_xfer,
                                });
      PROC(CmdFillBuffer)(cb, buf, 0, 256, 0xdeadbeefu);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      if (stale && color_comp) {
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 2);
         struct hk_cs *c = last_render(cmd);
         CHECK(c && c != b && waits_for(c->sync.dep, b));
         struct hk_cs *f = NULL;
         list_for_each_entry(struct hk_cs, it, &cmd->control_streams, node) {
            if (it->type == HK_CS_CDM) {
               f = it;
               break;
            }
         }
         CHECK(f && f->sync.dep[HK_SYNC_VDM].cut == c);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      printf("ok   coalesce empty clear VDMs preserves sync barriers\n");
   }

   PROC(DestroyBuffer)(device, buf, NULL);
   PROC(FreeMemory)(device, buf_mem, NULL);
   destroy_target(&uncomp);
   destroy_target(&ds);
   destroy_target(&small_rt);
   for (unsigned i = 0; i < ARRAY_SIZE(rts); ++i)
      destroy_target(&rts[i]);
}

static VkPipeline
create_msaa4_pipeline(VkShaderModule vs, VkShaderModule fs,
                      VkPipelineLayout layout, VkFormat color_fmt)
{
   const VkPipelineShaderStageCreateInfo stages[] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vs,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = fs,
         .pName = "main",
      },
   };
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkViewport viewport = {.width = SIZE, .height = SIZE, .maxDepth = 1};
   const VkRect2D scissor = {.extent = {SIZE, SIZE}};
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &viewport,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .lineWidth = 1,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_4_BIT,
   };
   const VkPipelineColorBlendAttachmentState cba = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &cba,
   };
   const VkPipelineRenderingCreateInfo rci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &color_fmt,
   };
   const VkGraphicsPipelineCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rci,
      .stageCount = ARRAY_SIZE(stages),
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .layout = layout,
   };
   VkPipeline pipe;
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &pci, NULL,
                                       &pipe) == VK_SUCCESS);
   return pipe;
}

static void
check_carry_non_att_visible_clears(VkCommandPool pool, VkSampler sampler,
                                   VkShaderModule vs, VkShaderModule fs,
                                   VkShaderModule discard_fs)
{
   struct target rts[4];
   for (unsigned i = 0; i < ARRAY_SIZE(rts); ++i) {
      rts[i] = create_custom_target(
         COLOR_FORMAT, VK_IMAGE_ASPECT_COLOR_BIT, SIZE, SIZE,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
   }

   /* Pick a sampled source whose bloom does not collide with any rt[0..3]. */
   struct target discarded[64];
   unsigned ndiscarded = 0;
   struct target safe_src = create_custom_target(
      COLOR_FORMAT, VK_IMAGE_ASPECT_COLOR_BIT, SIZE, SIZE,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
   uint64_t rts_bloom = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(rts); ++i)
      rts_bloom |= bloom(&rts[i]);
   while ((bloom(&safe_src) & rts_bloom) &&
          ndiscarded < ARRAY_SIZE(discarded)) {
      discarded[ndiscarded++] = safe_src;
      safe_src = create_custom_target(
         COLOR_FORMAT, VK_IMAGE_ASPECT_COLOR_BIT, SIZE, SIZE,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
   }
   for (unsigned i = 0; i < ndiscarded; ++i)
      destroy_target(&discarded[i]);
   CHECK(!(bloom(&safe_src) & rts_bloom));

   VkDescriptorSet safe_set = create_view_set(KNOWN, sampler, safe_src.view);
   VkDescriptorSet rt0_set = create_view_set(KNOWN, sampler, rts[0].view);
   VkDescriptorSet uab_set = create_view_set(UNKNOWN, sampler, safe_src.view);
   VkPipeline dyn_color = create_dynamic_pipeline(
      vs, fs, binds[KNOWN].layout, COLOR_FORMAT, VK_FORMAT_UNDEFINED,
      VK_FORMAT_UNDEFINED);
   VkPipeline dyn_color_uab = create_dynamic_pipeline(
      vs, fs, binds[UNKNOWN].layout, COLOR_FORMAT, VK_FORMAT_UNDEFINED,
      VK_FORMAT_UNDEFINED);

   const bool carry_active =
      agx_chip_agx3_path(dev->dev.chip) &&
      hk_pass_merge_supported(dev->dev.chip);
   const bool stale = agx_chip_raw_metadata_writes_stale(dev->dev.chip);
   const bool color_comp = ail_is_level_logically_compressed(
      &hk_image_from_handle(rts[0].image)->planes[0].layout, 0);
   const bool bloom_disjoint = (bloom(&safe_src) & rts_bloom) == 0;
   if (carry_active)
      CHECK(bloom_disjoint);

   /* 1. Back-to-back empty clear passes separated by SHADER_READ barriers
    * (DXVK/NMS pattern), followed by a disjoint draw pass and then draws into
    * all 4 cleared targets: all 4 empty clear VDMs are eliminated (4 -> 0). */
   {
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      for (unsigned i = 0; i < ARRAY_SIZE(rts); ++i) {
         record_empty_color_clear(cb, &rts[i], SIZE, SIZE, 0.1f * (float)(i + 1));
         image_barrier(cb, &rts[i], VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_GENERAL);
      }

      /* Intervening disjoint draw pass that does not sample rts[0..3]. */
      begin_render(cb, &other, VK_IMAGE_LAYOUT_GENERAL);
      draw(cb, dyn_color, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);

      /* Consumer passes rendering into rts[0..3] under GENERAL layout. */
      for (unsigned i = 0; i < ARRAY_SIZE(rts); ++i) {
         const VkRenderingAttachmentInfo att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = rts[i].view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         const VkRenderingInfo rp = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {.extent = {SIZE, SIZE}},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &att,
         };
         PROC(CmdBeginRendering)(cb, &rp);
         draw(cb, dyn_color, KNOWN, safe_set);
         PROC(CmdEndRendering)(cb);
      }
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      if (carry_active && bloom_disjoint) {
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 1 + ARRAY_SIZE(rts));
         CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 0);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      printf("%s carry non_att_visible clears across barriers and disjoint pass\n",
             (carry_active && bloom_disjoint) ? "ok  " : "skip");
   }

   /* 2. Per-clear SHADER_READ barriers followed by EndCommandBuffer: all 4
    * clears stay deferred together so HAL300 coalesces 4 -> 1 VDM and AGX3B
    * unkeeps them into a single batched CDM fill. */
   {
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      for (unsigned i = 0; i < ARRAY_SIZE(rts); ++i) {
         record_empty_color_clear(cb, &rts[i], SIZE, SIZE, 0.2f * (float)(i + 1));
         image_barrier(cb, &rts[i], VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_GENERAL);
      }
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      if (carry_active && color_comp) {
         if (stale) {
            CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 1);
            CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 0);
         } else {
            CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 0);
            CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 1);
         }
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      printf("%s carry non_att_visible unlocks coalesce/batch at EndCB\n",
             (carry_active && color_comp) ? "ok  " : "skip");
   }

   /* 3. Negative safety: intervening draw samples rt[0] (or uses UAB) ->
    * rt[0]'s clear VDM MUST stay committed ahead of the reader pass and MUST
    * NOT be dropped when a later pass renders to rt[0]. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      record_empty_color_clear(cb, &rts[0], SIZE, SIZE, 0.3f);
      struct hk_cs *clear_vdm = last_render(cmd);
      image_barrier(cb, &rts[0], VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_GENERAL);

      begin_render(cb, &other, VK_IMAGE_LAYOUT_GENERAL);
      if (mode == 0)
         draw(cb, dyn_color, KNOWN, rt0_set);
      else
         draw(cb, dyn_color_uab, UNKNOWN, uab_set);
      PROC(CmdEndRendering)(cb);
      struct hk_cs *reader_vdm = last_render(cmd);

      const VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = rts[0].view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rp = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      PROC(CmdBeginRendering)(cb, &rp);
      draw(cb, dyn_color, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      if (carry_active) {
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 3);
         CHECK(clear_vdm && reader_vdm &&
               list_first_entry(&cmd->control_streams, struct hk_cs, node) ==
                  clear_vdm);
         CHECK(waits_for(reader_vdm->sync.dep, clear_vdm));
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }
   printf("%s carry non_att_visible commits on direct read and UAB\n",
          carry_active ? "ok  " : "skip");

   /* 4. Adversarial contrasting workload: pass-merge preservation.
    * Clear rt[0] -> SHADER_READ barrier -> Draw R1(other) -> Draw R2(other)
    * (mergeable into R1) MUST still merge R1+R2 into a single VDM! */
   {
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      record_empty_color_clear(cb, &rts[0], SIZE, SIZE, 0.4f);
      image_barrier(cb, &rts[0], VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_GENERAL);

      const VkRenderingAttachmentInfo att1 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = other.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingAttachmentInfo att2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = other.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rp1 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att1,
      };
      const VkRenderingInfo rp2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att2,
      };
      PROC(CmdBeginRendering)(cb, &rp1);
      draw(cb, dyn_color, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);
      struct hk_cs *r1 = last_render(cmd);

      PROC(CmdBeginRendering)(cb, &rp2);
      draw(cb, dyn_color, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);
      struct hk_cs *r2 = last_render(cmd);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      if (carry_active) {
         CHECK(r1 && r2 && r1 == r2);
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 2);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      printf("%s carry non_att_visible preserves subsequent pass merge\n",
             carry_active ? "ok  " : "skip");
   }

   /* 5. Adversarial oscillation stress loop: repeated clear -> barrier ->
    * unrelated pass -> reader pass -> overwrite pass with zero stale state. */
   {
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      for (unsigned iter = 0; iter < 6; ++iter) {
         record_empty_color_clear(cb, &rts[0], SIZE, SIZE,
                                  0.1f * (float)(iter + 1));
         image_barrier(cb, &rts[0], VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_GENERAL);
         begin_render(cb, &other, VK_IMAGE_LAYOUT_GENERAL);
         draw(cb, dyn_color, KNOWN, (iter & 1) ? rt0_set : safe_set);
         PROC(CmdEndRendering)(cb);
         const VkRenderingAttachmentInfo att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = rts[0].view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         const VkRenderingInfo rp = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {.extent = {SIZE, SIZE}},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &att,
         };
         PROC(CmdBeginRendering)(cb, &rp);
         draw(cb, dyn_color, KNOWN, safe_set);
         PROC(CmdEndRendering)(cb);
      }
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      if (carry_active && bloom_disjoint) {
         /* Even iters (3) drop the clear (2 VDMs each); odd iters (3) read rt0
          * so keep the clear (3 VDMs each) -> 3*2 + 3*3 = 15 VDMs total. */
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 15);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      printf("%s carry non_att_visible oscillation stress loop\n",
             (carry_active && bloom_disjoint) ? "ok  " : "skip");
   }

   /* 6. Adversarial contrasting workload (HAL300 & AGX3B):
    * C1..C4 -> SHADER_READ barrier -> disjoint draw pass D (never reads
    * C1..C4) -> EndCB. Both HAL300 and AGX3B coalesce C1..C4 in place ahead of
    * D into 1 VDM (2 VDMs total, 0 CDMs, matching baseline with zero post-D
    * CDM hop or barrier) and keep D's cross-CB render-pack tail open. */
   {
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      for (unsigned i = 0; i < ARRAY_SIZE(rts); ++i)
         record_empty_color_clear(cb, &rts[i], SIZE, SIZE, 0.25f * (float)(i + 1));
      for (unsigned i = 0; i < ARRAY_SIZE(rts); ++i) {
         image_barrier(cb, &rts[i], VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_GENERAL);
      }
      begin_render(cb, &other, VK_IMAGE_LAYOUT_GENERAL);
      draw(cb, dyn_color, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);
      struct hk_cs *d_vdm = last_render(cmd);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      if (carry_active && color_comp && bloom_disjoint) {
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 2);
         CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 0);
         CHECK(d_vdm && last_render(cmd) == d_vdm);
         CHECK(cmd->render_pack.tail);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      printf("%s carry non_att_visible contrasting C1..C4->bar->D->EndCB\n",
             (carry_active && color_comp && bloom_disjoint) ? "ok  " : "skip");
   }

   /* 7. Partial read eviction + in-place coalesce parity:
    * C1..C4 -> bar -> D(reads rt0) -> EndCB. Evicting on rt[0]'s hit coalesces
    * C1..C4 in place ahead of D into 1 VDM (2 VDMs total, 0 CDMs, matching
    * baseline on both HAL300 and AGX3B) with D waiting on the coalesced clear. */
   {
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      for (unsigned i = 0; i < ARRAY_SIZE(rts); ++i) {
         record_empty_color_clear(cb, &rts[i], SIZE, SIZE, 0.15f * (float)(i + 1));
         image_barrier(cb, &rts[i], VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_GENERAL);
      }

      begin_render(cb, &other, VK_IMAGE_LAYOUT_GENERAL);
      draw(cb, dyn_color, KNOWN, rt0_set);
      PROC(CmdEndRendering)(cb);
      struct hk_cs *d_vdm = last_render(cmd);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      if (carry_active && color_comp) {
         struct hk_cs *first_vdm =
            list_first_entry(&cmd->control_streams, struct hk_cs, node);
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 2);
         CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 0);
         CHECK(first_vdm && d_vdm && first_vdm != d_vdm &&
               waits_for(d_vdm->sync.dep, first_vdm));
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      printf("%s carry non_att_visible partial read coalesces in place to base count\n",
             (carry_active && color_comp) ? "ok  " : "skip");
   }

   /* 8. Negative safety: descriptor-buffer read fails closed and commits
    * carried clear ahead of the reader pass. */
   if (descriptor_buffer.supported) {
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      record_empty_color_clear(cb, &rts[0], SIZE, SIZE, 0.35f);
      struct hk_cs *clear_vdm = last_render(cmd);
      image_barrier(cb, &rts[0], VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_GENERAL);

      begin_render(cb, &other, VK_IMAGE_LAYOUT_GENERAL);
      draw(cb, binds[BUFFER].pipeline, BUFFER, VK_NULL_HANDLE);
      PROC(CmdEndRendering)(cb);
      struct hk_cs *reader_vdm = last_render(cmd);

      const VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = rts[0].view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rp = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      PROC(CmdBeginRendering)(cb, &rp);
      draw(cb, dyn_color, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      if (carry_active) {
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 3);
         CHECK(clear_vdm && reader_vdm &&
               waits_for(reader_vdm->sync.dep, clear_vdm));
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      printf("%s carry non_att_visible commits on descriptor buffer read\n",
             carry_active ? "ok  " : "skip");
   }

   /* 9. Negative safety: mid-pass barrier split commits carried non_att_visible
    * clears in place so a subsequent pass on rt[0] cannot drop the clear. */
   {
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      record_empty_color_clear(cb, &rts[0], SIZE, SIZE, 0.45f);
      struct hk_cs *clear_vdm = last_render(cmd);
      image_barrier(cb, &rts[0], VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_GENERAL);

      begin_render(cb, &other, VK_IMAGE_LAYOUT_GENERAL);
      draw(cb, dyn_color, KNOWN, safe_set);
      const VkMemoryBarrier2 split_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo split_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &split_mb,
      };
      PROC(CmdPipelineBarrier2)(cb, &split_dep);
      draw(cb, dyn_color, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);

      const VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = rts[0].view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rp = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      PROC(CmdBeginRendering)(cb, &rp);
      draw(cb, dyn_color, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      if (carry_active) {
         CHECK(clear_vdm &&
               list_first_entry(&cmd->control_streams, struct hk_cs, node) ==
                  clear_vdm);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      printf("%s carry non_att_visible commits on mid-pass split\n",
             carry_active ? "ok  " : "skip");
   }

   /* 10. kept_vdm_merge safety: Clear rt[0] -> bar(SHADER_READ) -> R1(other,
    * safe_set) -> R2(other, rt0_set). R2 merges into R1, commits rt[0] ahead
    * of R1+R2, and R1+R2 waits on rt[0]'s clear VDM. */
   {
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      record_empty_color_clear(cb, &rts[0], SIZE, SIZE, 0.55f);
      struct hk_cs *clear_vdm = last_render(cmd);
      image_barrier(cb, &rts[0], VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_GENERAL);

      const VkRenderingAttachmentInfo att1 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = other.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingAttachmentInfo att2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = other.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rp1 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att1,
      };
      const VkRenderingInfo rp2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att2,
      };
      PROC(CmdBeginRendering)(cb, &rp1);
      draw(cb, dyn_color, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);
      struct hk_cs *r1 = last_render(cmd);

      PROC(CmdBeginRendering)(cb, &rp2);
      draw(cb, dyn_color, KNOWN, rt0_set);
      PROC(CmdEndRendering)(cb);
      struct hk_cs *r2 = last_render(cmd);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      if (carry_active) {
         CHECK(r1 && r2 && r1 == r2);
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 2);
         CHECK(clear_vdm && waits_for(r1->sync.dep, clear_vdm));
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      printf("%s carry non_att_visible kept_vdm_merge orders R2 read after clear\n",
             carry_active ? "ok  " : "skip");
   }

   /* 11. Multi-clear eviction coalescing parity: C1..C4 -> bar -> D where D
    * triggers UAB or a mid-pass barrier split MUST coalesce C1..C4 in place
    * ahead of D (2 VDMs for UAB; 3 VDMs for split), matching baseline. */
   for (unsigned kind = 0; kind < 2; ++kind) {
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      for (unsigned i = 0; i < ARRAY_SIZE(rts); ++i) {
         record_empty_color_clear(cb, &rts[i], SIZE, SIZE, 0.2f * (float)(i + 1));
         image_barrier(cb, &rts[i], VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_GENERAL);
      }
      begin_render(cb, &other, VK_IMAGE_LAYOUT_GENERAL);
      if (kind == 0) {
         draw(cb, dyn_color_uab, UNKNOWN, uab_set);
      } else {
         draw(cb, dyn_color, KNOWN, safe_set);
         const VkMemoryBarrier2 split_mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         };
         const VkDependencyInfo split_dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &split_mb,
         };
         PROC(CmdPipelineBarrier2)(cb, &split_dep);
         draw(cb, dyn_color, KNOWN, safe_set);
      }
      PROC(CmdEndRendering)(cb);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      if (carry_active && color_comp) {
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == (kind == 0 ? 2u : 3u));
         CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 0);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }
   printf("%s carry non_att_visible multi-clear UAB and split coalesce in place\n",
          (carry_active && color_comp) ? "ok  " : "skip");

   /* 12. Multi-clear descriptor-buffer eviction parity for BOTH LOAD and CLEAR
    * passes: C1..C4 -> bar -> D(desc-buf) MUST yield 2 VDMs, 0 CDMs. */
   if (descriptor_buffer.supported) {
      for (unsigned use_load = 0; use_load < 2; ++use_load) {
         VkCommandBuffer cb = begin_command_buffer(pool);
         VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
         for (unsigned i = 0; i < ARRAY_SIZE(rts); ++i) {
            record_empty_color_clear(cb, &rts[i], SIZE, SIZE,
                                     0.2f * (float)(i + 1));
            image_barrier(cb, &rts[i], VK_IMAGE_ASPECT_COLOR_BIT,
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                          VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                             VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                          VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                          VK_IMAGE_LAYOUT_GENERAL);
         }
         const VkRenderingAttachmentInfo att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = other.view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            .loadOp = use_load ? VK_ATTACHMENT_LOAD_OP_LOAD
                               : VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         const VkRenderingInfo rp = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {.extent = {SIZE, SIZE}},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &att,
         };
         PROC(CmdBeginRendering)(cb, &rp);
         draw(cb, binds[BUFFER].pipeline, BUFFER, VK_NULL_HANDLE);
         PROC(CmdEndRendering)(cb);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

         if (carry_active && color_comp) {
            CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 2);
            CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 0);
         }
         PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      }
      printf("%s carry non_att_visible multi-clear desc-buf LOAD+CLEAR coalesce\n",
             (carry_active && color_comp) ? "ok  " : "skip");
   }

   /* 13. Dual-run coalescing: C1..C4 -> bar -> D -> C5, C6 -> EndCB.
    * Both the pre-D run and the tail run coalesce independently (3 VDMs on
    * HAL300; 2 VDMs + 1 tail CDM on AGX3B), matching baseline. */
   {
      struct target tail_rts[2];
      for (unsigned i = 0; i < 2; ++i) {
         tail_rts[i] = create_custom_target(
            COLOR_FORMAT, VK_IMAGE_ASPECT_COLOR_BIT, SIZE, SIZE,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
      }
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      for (unsigned i = 0; i < ARRAY_SIZE(rts); ++i) {
         record_empty_color_clear(cb, &rts[i], SIZE, SIZE, 0.1f * (float)(i + 1));
         image_barrier(cb, &rts[i], VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_GENERAL);
      }
      begin_render(cb, &other, VK_IMAGE_LAYOUT_GENERAL);
      draw(cb, dyn_color, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);
      for (unsigned i = 0; i < 2; ++i)
         record_empty_color_clear(cb, &tail_rts[i], SIZE, SIZE, 0.6f + 0.1f * i);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      if (carry_active && color_comp) {
         if (stale) {
            CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 3);
            CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 0);
         } else {
            CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 2);
            CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 1);
         }
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      for (unsigned i = 0; i < 2; ++i)
         destroy_target(&tail_rts[i]);
      printf("%s carry non_att_visible dual-run C1..C4->bar->D->C5,C6->EndCB\n",
             (carry_active && color_comp && bloom_disjoint) ? "ok  " : "skip");
   }

   /* 14. Multi-clear pass-merge preservation: C1..C4 -> bar -> R1(other) ->
    * R2(other, LOAD). R2 MUST merge into R1 even with 4 kept clear VDMs, and
    * C1..C4 MUST coalesce in place ahead of R1+R2 (2 VDMs total). */
   {
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      for (unsigned i = 0; i < ARRAY_SIZE(rts); ++i) {
         record_empty_color_clear(cb, &rts[i], SIZE, SIZE, 0.15f * (float)(i + 1));
         image_barrier(cb, &rts[i], VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_GENERAL);
      }
      const VkRenderingAttachmentInfo att1 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = other.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingAttachmentInfo att2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = other.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rp1 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att1,
      };
      const VkRenderingInfo rp2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att2,
      };
      PROC(CmdBeginRendering)(cb, &rp1);
      draw(cb, dyn_color, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);
      struct hk_cs *r1 = last_render(cmd);

      PROC(CmdBeginRendering)(cb, &rp2);
      draw(cb, dyn_color, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);
      struct hk_cs *r2 = last_render(cmd);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      if (carry_active && color_comp) {
         CHECK(r1 && r2 && r1 == r2);
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 2);
         CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 0);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      printf("%s carry non_att_visible 4-clear pass merge + in-place coalesce\n",
             (carry_active && color_comp) ? "ok  " : "skip");
   }

   /* 15. Fast-path preservation with carried clears:
    * 15a. Single carried clear preserves cross-CB render-pack tail.
    * 15b. Carried clears preserve trailing vkCmdCopyImage2 EOT fold. */
   {
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      record_empty_color_clear(cb, &rts[0], SIZE, SIZE, 0.3f);
      image_barrier(cb, &rts[0], VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_GENERAL);
      begin_render(cb, &other, VK_IMAGE_LAYOUT_GENERAL);
      draw(cb, dyn_color, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      if (carry_active && bloom_disjoint) {
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 2);
         CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 0);
         CHECK(cmd->render_pack.tail);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);

      struct target copy_src = create_custom_target(
         COLOR_FORMAT, VK_IMAGE_ASPECT_COLOR_BIT, SIZE, SIZE,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
      struct target copy_dst = create_custom_target(
         COLOR_FORMAT, VK_IMAGE_ASPECT_COLOR_BIT, SIZE, SIZE,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
      const bool copy_disjoint =
         (bloom(&safe_src) & (bloom(&rts[0]) | bloom(&rts[1]) | bloom(&copy_dst))) == 0;

      cb = begin_command_buffer(pool);
      cmd = hk_cmd_buffer_from_handle(cb);
      record_empty_color_clear(cb, &rts[0], SIZE, SIZE, 0.3f);
      record_empty_color_clear(cb, &rts[1], SIZE, SIZE, 0.4f);
      image_barrier(cb, &rts[0], VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_GENERAL);
      image_barrier(cb, &rts[1], VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_GENERAL);

      const VkRenderingAttachmentInfo catt = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = copy_src.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo crp = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &catt,
      };
      PROC(CmdBeginRendering)(cb, &crp);
      draw(cb, dyn_color, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);
      image_barrier(cb, &copy_src, VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_PIPELINE_STAGE_2_COPY_BIT,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
      const VkImageCopy2 copy_reg = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .extent = {SIZE, SIZE, 1},
      };
      const VkCopyImageInfo2 copy_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = copy_src.image,
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = copy_dst.image,
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &copy_reg,
      };
      PROC(CmdCopyImage2)(cb, &copy_info);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      if (carry_active && color_comp && copy_disjoint) {
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 2);
         CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 0);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      destroy_target(&copy_src);
      destroy_target(&copy_dst);
      printf("%s carry non_att_visible preserves render-pack tail and copy fold\n",
             (carry_active && color_comp && copy_disjoint) ? "ok  " : "skip");
   }

   /* 16. No extra wait on D for unrelated work:
    * C1..C4 -> bar(->FRAGMENT) -> D -> unrelated vkCmdCopyBufferToImage (which
    * immediately flushes deferred clears before emitting a CDM upload stream).
    * Both HAL300 and AGX3B MUST leave C1..C4 in place ahead of D (coalesced to
    * 1 VDM, 0 clear CDMs) so the unrelated upload CDM does NOT wait on D. */
   {
      struct target upload_dst = create_custom_target(
         COLOR_FORMAT, VK_IMAGE_ASPECT_COLOR_BIT, 16, 16,
         VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
      VkBuffer buf;
      VkDeviceMemory buf_mem;
      const VkBufferCreateInfo bci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = 16 * 16 * 4,
         .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      };
      CHECK(PROC(CreateBuffer)(device, &bci, NULL, &buf) == VK_SUCCESS);
      VkMemoryRequirements breq;
      PROC(GetBufferMemoryRequirements)(device, buf, &breq);
      const VkMemoryAllocateInfo bmai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = breq.size,
         .memoryTypeIndex = 0,
      };
      CHECK(PROC(AllocateMemory)(device, &bmai, NULL, &buf_mem) == VK_SUCCESS);
      CHECK(PROC(BindBufferMemory)(device, buf, buf_mem, 0) == VK_SUCCESS);

      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      for (unsigned i = 0; i < ARRAY_SIZE(rts); ++i) {
         record_empty_color_clear(cb, &rts[i], SIZE, SIZE, 0.2f * (float)(i + 1));
         image_barrier(cb, &rts[i], VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_GENERAL);
      }
      begin_render(cb, &other, VK_IMAGE_LAYOUT_GENERAL);
      draw(cb, dyn_color, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);
      struct hk_cs *d_vdm = last_render(cmd);
      const VkBufferImageCopy copy_reg = {
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {16, 16, 1},
      };
      PROC(CmdCopyBufferToImage)(cb, buf, upload_dst.image,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                 &copy_reg);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      if (carry_active && color_comp && bloom_disjoint) {
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 2);
         CHECK(count_streams_of_type(cmd, HK_CS_CDM) >= 1);
         struct hk_cs *upload_cdm = NULL;
         list_for_each_entry(struct hk_cs, it, &cmd->control_streams, node) {
            if (it->type == HK_CS_CDM) {
               upload_cdm = it;
               break;
            }
         }
         CHECK(d_vdm && upload_cdm && !waits_for(upload_cdm->sync.dep, d_vdm));
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      PROC(DestroyBuffer)(device, buf, NULL);
      PROC(FreeMemory)(device, buf_mem, NULL);
      destroy_target(&upload_dst);
      printf("%s carry non_att_visible unrelated CDM does not wait on D\n",
             (carry_active && color_comp && bloom_disjoint) ? "ok  " : "skip");
   }

   /* 17. FS2CS interaction while carry is active:
    * C1..C4 -> bar -> fullscreen DONT_CARE pass D on an uncompressed R32_UINT
    * storage-capable target (actually triggers FS2CS -> CDM on FS2CS-enabled
    * chips) -> EndCB. C1..C4 MUST coalesce in place ahead of D into 1 clear
    * VDM while D executes as FS2CS CDM with 0 stale carry state. */
   {
      const uint32_t fs2cs_sz = 128;
      struct target fs2cs_rt = create_custom_target(
         COLOR_FORMAT, VK_IMAGE_ASPECT_COLOR_BIT, fs2cs_sz, fs2cs_sz,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT);
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      for (unsigned i = 0; i < ARRAY_SIZE(rts); ++i) {
         record_empty_color_clear(cb, &rts[i], SIZE, SIZE, 0.25f * (float)(i + 1));
         image_barrier(cb, &rts[i], VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_GENERAL);
      }
      const VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = fs2cs_rt.view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rp = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {fs2cs_sz, fs2cs_sz}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      PROC(CmdBeginRendering)(cb, &rp);
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, dyn_color);
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  binds[KNOWN].layout, 0, 1, &safe_set, 0,
                                  NULL);
      PROC(CmdDraw)(cb, 3, 1, 0, 0);
      PROC(CmdEndRendering)(cb);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      const bool fs2cs_chip =
         carry_active && color_comp && hk_fs2cs_supported_chip(dev->dev.chip);
      if (fs2cs_chip) {
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 1);
         CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 1);
      } else if (carry_active && color_comp) {
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 2);
         CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 0);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      destroy_target(&fs2cs_rt);
      printf("%s carry non_att_visible FS2CS hold/release/execute coalesces cleanly\n",
             (carry_active && color_comp) ? "ok  " : "skip");
   }

   /* 18. Plain attachment-only clears + pass merge (contrasting regression
    * check): C1..C4 (NO shader-read barrier) -> D1(other) -> D2(other, LOAD)
    * -> G(C1..C4, LOAD). D1+D2 MUST merge into 1 VDM AND keep C1..C4 deferred
    * so G absorbs all 4 clears as load-op clears (2 VDMs total, 0 clear VDMs,
    * 0 CDMs). */
   {
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      for (unsigned i = 0; i < ARRAY_SIZE(rts); ++i)
         record_empty_color_clear(cb, &rts[i], SIZE, SIZE, 0.1f * (float)(i + 1));

      const VkRenderingAttachmentInfo att1 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = other.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingAttachmentInfo att2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = other.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rp1 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att1,
      };
      const VkRenderingInfo rp2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att2,
      };
      PROC(CmdBeginRendering)(cb, &rp1);
      draw(cb, dyn_color, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);
      struct hk_cs *r1 = last_render(cmd);

      PROC(CmdBeginRendering)(cb, &rp2);
      draw(cb, dyn_color, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);
      struct hk_cs *r2 = last_render(cmd);

      VkRenderingAttachmentInfo g_atts[4];
      for (unsigned i = 0; i < ARRAY_SIZE(rts); ++i) {
         g_atts[i] = (VkRenderingAttachmentInfo){
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = rts[i].view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
      }
      const VkRenderingInfo grp = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = ARRAY_SIZE(g_atts),
         .pColorAttachments = g_atts,
      };
      VkPipeline g_pipe = create_dynamic_pipeline(
         vs, discard_fs, binds[KNOWN].layout, COLOR_FORMAT, VK_FORMAT_UNDEFINED,
         VK_FORMAT_UNDEFINED);
      PROC(CmdBeginRendering)(cb, &grp);
      draw(cb, g_pipe, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      if (carry_active) {
         CHECK(r1 && r2 && r1 == r2);
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 2);
         CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 0);
      }
      PROC(DestroyPipeline)(device, g_pipe, NULL);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      printf("%s plain clears stay deferred across pass merge and absorb in consumer\n",
             carry_active ? "ok  " : "skip");
   }

   /* 19. AGX3B plain-clear unkeep parity:
    * 19a. 4 mixed-extent plain clears -> D -> EndCB MUST still unkeep into
    * 1 batched CDM fill on non-stale chips (1 VDM + 1 CDM, NOT 5 VDMs).
    * 19b. C1(plain) -> D -> C2(plain) -> EndCB MUST still share 1 CDM fill. */
   {
      const uint32_t exts[4] = {64, 96, 128, 160};
      struct target mix[4];
      for (unsigned i = 0; i < 4; ++i) {
         mix[i] = create_custom_target(
            COLOR_FORMAT, VK_IMAGE_ASPECT_COLOR_BIT, exts[i], exts[i],
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
      }

      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      for (unsigned i = 0; i < 4; ++i)
         record_empty_color_clear(cb, &mix[i], exts[i], exts[i], 0.1f * (i + 1));
      begin_render(cb, &other, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
      draw(cb, dyn_color, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      const bool agx3b_unkeep = carry_active && !stale;
      if (agx3b_unkeep) {
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 1);
         CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 1);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);

      cb = begin_command_buffer(pool);
      cmd = hk_cmd_buffer_from_handle(cb);
      record_empty_color_clear(cb, &mix[0], exts[0], exts[0], 0.2f);
      begin_render(cb, &other, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
      draw(cb, dyn_color, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);
      record_empty_color_clear(cb, &mix[1], exts[1], exts[1], 0.3f);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      if (agx3b_unkeep) {
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 1);
         CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 1);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      for (unsigned i = 0; i < 4; ++i)
         destroy_target(&mix[i]);
      printf("%s AGX3B plain clears across D preserve batched CDM unkeep\n",
             agx3b_unkeep ? "ok  " : "skip");
   }

   /* 20. USC-invalidate elision preservation across in-place coalescing:
    * C1..C4 -> bar -> D1 -> bar -> D2 -> ... -> D6 -> EndCB. Coalescing C1..C4
    * in place ahead of D1..D6 MUST NOT cancel usc_inval_elided on D2..D6. */
   {
      const uint64_t saved_features = dev->dev.params.features;
      const bool saved_load_hazard_frag = dev->load_hazard_frag;
      dev->dev.params.features |=
         DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2 |
         DRM_ASAHI_FEATURE_VDM_USC_INVALIDATE;
      dev->load_hazard_frag = true;
      struct target chain_rts[6];
      for (unsigned i = 0; i < ARRAY_SIZE(chain_rts); ++i) {
         chain_rts[i] = create_custom_target(
            COLOR_FORMAT, VK_IMAGE_ASPECT_COLOR_BIT, SIZE, SIZE,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
      }
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      for (unsigned i = 0; i < ARRAY_SIZE(rts); ++i) {
         record_empty_color_clear(cb, &rts[i], SIZE, SIZE, 0.2f * (float)(i + 1));
         image_barrier(cb, &rts[i], VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_GENERAL);
      }
      struct hk_cs *chain_vdms[6] = {0};
      for (unsigned i = 0; i < ARRAY_SIZE(chain_rts); ++i) {
         if (i > 0) {
            const VkMemoryBarrier2 mb = {
               .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
               .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
               .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
               .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
               .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
            };
            const VkDependencyInfo dep = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .memoryBarrierCount = 1,
               .pMemoryBarriers = &mb,
            };
            PROC(CmdPipelineBarrier2)(cb, &dep);
         }
         begin_render(cb, &chain_rts[i], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
         draw(cb, dyn_color, KNOWN, safe_set);
         PROC(CmdEndRendering)(cb);
         chain_vdms[i] = last_render(cmd);
      }
      unsigned elided_before = 0;
      for (unsigned i = 1; i < ARRAY_SIZE(chain_vdms); ++i) {
         if (chain_vdms[i] && chain_vdms[i]->sync.usc_inval_elided)
            elided_before++;
      }
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      const bool elide_chip =
         carry_active && color_comp &&
         agx_chip_vdm_usc_inval_elide(dev->dev.chip) &&
         (dev->dev.params.features & DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2);
      if (carry_active && color_comp) {
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 1 + ARRAY_SIZE(chain_rts));
         CHECK(cmd->sync_pass_records_monotonic);
      }
      if (elide_chip) {
         unsigned elided = 0;
         for (unsigned i = 1; i < ARRAY_SIZE(chain_vdms); ++i) {
            if (chain_vdms[i] && chain_vdms[i]->sync.usc_inval_elided)
               elided++;
         }
         CHECK(elided_before >= 4);
         CHECK(elided == elided_before);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      for (unsigned i = 0; i < ARRAY_SIZE(chain_rts); ++i)
         destroy_target(&chain_rts[i]);
      dev->dev.params.features = saved_features;
      dev->load_hazard_frag = saved_load_hazard_frag;
      printf("%s carry non_att_visible preserves downstream USC-inval elision\n",
             elide_chip ? "ok  " : "skip");
   }

   /* 21. Remaining fast paths + pass-merge rollback with carried clears:
    * 21a. M5 superset upgrade (D1(other) -> D2(other + depth)) with carried clear.
    * 21b. MSAA 4x resolve fold with carried clear (disjoint folds, overlap refuses).
    * 21c. Dual-store copy-pass candidate stays active with carried clear.
    * 21d. Pass-merge rollback (deferred_color_mask -> UAB) preserves plain clears. */
   {
      /* 21a: M5 superset upgrade */
      struct target depth_rt = create_custom_target(
         VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT, SIZE, SIZE,
         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
      VkPipeline dyn_color_depth = create_dynamic_pipeline(
         vs, fs, binds[KNOWN].layout, COLOR_FORMAT, VK_FORMAT_D32_SFLOAT,
         VK_FORMAT_UNDEFINED);
      VkCommandBuffer cb = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      record_empty_color_clear(cb, &rts[0], SIZE, SIZE, 0.25f);
      image_barrier(cb, &rts[0], VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_GENERAL);
      const VkRenderingAttachmentInfo catt1 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = other.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingAttachmentInfo catt2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = other.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingAttachmentInfo datt = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = depth_rt.view,
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rp1 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &catt1,
      };
      const VkRenderingInfo rp2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &catt2,
         .pDepthAttachment = &datt,
      };
      PROC(CmdBeginRendering)(cb, &rp1);
      draw(cb, dyn_color, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);
      struct hk_cs *r1 = last_render(cmd);
      const bool superset_armed = cmd->m5_superset.patchable;
      PROC(CmdBeginRendering)(cb, &rp2);
      draw(cb, dyn_color_depth, KNOWN, safe_set);
      PROC(CmdEndRendering)(cb);
      struct hk_cs *r2 = last_render(cmd);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      if (carry_active) {
         CHECK(superset_armed);
         CHECK(r1 && r2 && r1 == r2);
         CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 2);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      PROC(DestroyPipeline)(device, dyn_color_depth, NULL);
      destroy_target(&depth_rt);

      /* 21b: MSAA 4x resolve fold (disjoint folds; overlapping dst refuses) */
      const VkImageCreateInfo msaa_ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .extent = {SIZE, SIZE, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_4_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      };
      struct target msaa4 = {0};
      CHECK(PROC(CreateImage)(device, &msaa_ici, NULL, &msaa4.image) == VK_SUCCESS);
      VkMemoryRequirements mreq;
      PROC(GetImageMemoryRequirements)(device, msaa4.image, &mreq);
      msaa4.memory = allocate(mreq.size, mreq.memoryTypeBits, 0);
      CHECK(PROC(BindImageMemory)(device, msaa4.image, msaa4.memory, 0) == VK_SUCCESS);
      const VkImageViewCreateInfo miv = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = msaa4.image,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      CHECK(PROC(CreateImageView)(device, &miv, NULL, &msaa4.view) == VK_SUCCESS);
      struct target res_dst = create_custom_target(
         VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, SIZE, SIZE,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            VK_IMAGE_USAGE_SAMPLED_BIT);
      VkPipeline msaa4_pipe = create_msaa4_pipeline(
         vs, discard_fs, binds[KNOWN].layout, VK_FORMAT_R8G8B8A8_UNORM);
      for (unsigned overlap = 0; overlap < 2; ++overlap) {
         struct target *cleared_rt = overlap ? &res_dst : &rts[0];
         cb = begin_command_buffer(pool);
         cmd = hk_cmd_buffer_from_handle(cb);
         record_empty_color_clear(cb, cleared_rt, SIZE, SIZE, 0.35f);
         image_barrier(cb, cleared_rt, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_GENERAL);
         const VkRenderingAttachmentInfo matt = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = msaa4.view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         const VkRenderingInfo mrp = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {.extent = {SIZE, SIZE}},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &matt,
         };
         PROC(CmdBeginRendering)(cb, &mrp);
         PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, msaa4_pipe);
         PROC(CmdDraw)(cb, 3, 1, 0, 0);
         PROC(CmdEndRendering)(cb);
         const bool resolve_armed = cmd->state.pending_msaa_resolve.cs != NULL;
         image_barrier(cb, &msaa4, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_RESOLVE_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
         const VkImageResolve2 rreg = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2,
            .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .extent = {SIZE, SIZE, 1},
         };
         const VkResolveImageInfo2 rinfo = {
            .sType = VK_STRUCTURE_TYPE_RESOLVE_IMAGE_INFO_2,
            .srcImage = msaa4.image,
            .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .dstImage = res_dst.image,
            .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .regionCount = 1,
            .pRegions = &rreg,
         };
         PROC(CmdResolveImage2)(cb, &rinfo);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         if (carry_active) {
            CHECK(resolve_armed);
            const unsigned total = count_streams_of_type(cmd, HK_CS_VDM) +
                                   count_streams_of_type(cmd, HK_CS_CDM);
            if (!overlap) {
               if (!agx_chip_g17_m5(dev->dev.chip)) {
                  CHECK(count_streams_of_type(cmd, HK_CS_VDM) == 2);
                  CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 0);
               }
            } else {
               CHECK(total >= 3);
            }
         }
         PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      }
      PROC(DestroyPipeline)(device, msaa4_pipe, NULL);
      destroy_target(&res_dst);
      destroy_target(&msaa4);

      /* 21c: Dual-store copy-pass candidate stays active with carried clears */
      {
         struct target ds_dst = create_custom_target(
            COLOR_FORMAT, VK_IMAGE_ASPECT_COLOR_BIT, SIZE, SIZE,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
         cb = begin_command_buffer(pool);
         cmd = hk_cmd_buffer_from_handle(cb);
         record_empty_color_clear(cb, &rts[0], SIZE, SIZE, 0.3f);
         image_barrier(cb, &rts[0], VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_GENERAL);
         begin_render(cb, &other, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
         draw(cb, dyn_color, KNOWN, safe_set);
         PROC(CmdEndRendering)(cb);
         const bool ds_armed = cmd->state.pending_dual_store.cs != NULL;
         const VkRenderingAttachmentInfo dsa = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = ds_dst.view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         const VkRenderingInfo dsrp = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {.extent = {SIZE, SIZE}},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &dsa,
         };
         PROC(CmdBeginRendering)(cb, &dsrp);
         const bool ds_copy_active =
            cmd->state.pending_dual_store.copy_pass_active;
         draw(cb, dyn_color, KNOWN, safe_set);
         PROC(CmdEndRendering)(cb);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         if (carry_active) {
            CHECK(ds_armed);
            CHECK(ds_copy_active);
         }
         PROC(FreeCommandBuffers)(device, pool, 1, &cb);
         destroy_target(&ds_dst);
      }

      /* 21d: Real pass-merge rollback via deferred_color_mask (D1 writes
       * other + depth_rb, D2 continues with color_b LOAD + depth_rb LOAD so
       * deferred_color_mask != 0 and current_cs.gfx == r1_rb before D2's
       * draw triggers hk_m5_materialize_deferred_colors()):
       * - mode 0: plain clears rts[0..1] survive rollback and absorb in
       *   G(rt0), G(rt1) (4 VDMs, 0 CDMs).
       * - mode 1: non_att_visible clears rts[0..1], D2 draws safe_set; clears
       *   are re-armed on rollback, survive D2, and absorb in G(rt0..1)
       *   (4 VDMs, 0 CDMs).
       * - mode 2: non_att_visible clears rts[0..1], D2 draws uab_set; clears
       *   are re-armed on rollback, evicted at EndRendering(D2), and coalesced
       *   in place ahead of D1 (5 VDMs, 0 CDMs). */
      {
         struct target depth_rb = create_custom_target(
            VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT, SIZE, SIZE,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
         struct target color_b = create_custom_target(
            COLOR_FORMAT, VK_IMAGE_ASPECT_COLOR_BIT, SIZE, SIZE,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
         VkPipeline dyn_rb = create_dynamic_pipeline(
            vs, fs, binds[KNOWN].layout, COLOR_FORMAT, VK_FORMAT_D32_SFLOAT,
            VK_FORMAT_UNDEFINED);
         VkPipeline dyn_rb_uab = create_dynamic_pipeline(
            vs, fs, binds[UNKNOWN].layout, COLOR_FORMAT, VK_FORMAT_D32_SFLOAT,
            VK_FORMAT_UNDEFINED);
         for (unsigned mode = 0; mode < 3; ++mode) {
            cb = begin_command_buffer(pool);
            cmd = hk_cmd_buffer_from_handle(cb);
            for (unsigned i = 0; i < 2; ++i) {
               record_empty_color_clear(cb, &rts[i], SIZE, SIZE, 0.1f * (i + 1));
               if (mode > 0) {
                  image_barrier(cb, &rts[i], VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                VK_IMAGE_LAYOUT_GENERAL);
               }
            }
            const VkRenderingAttachmentInfo d1_c = {
               .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
               .imageView = other.view,
               .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
               .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
               .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            };
            const VkRenderingAttachmentInfo d1_z = {
               .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
               .imageView = depth_rb.view,
               .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
               .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
               .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            };
            const VkRenderingInfo d1_rp = {
               .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
               .renderArea = {.extent = {SIZE, SIZE}},
               .layerCount = 1,
               .colorAttachmentCount = 1,
               .pColorAttachments = &d1_c,
               .pDepthAttachment = &d1_z,
            };
            PROC(CmdBeginRendering)(cb, &d1_rp);
            draw(cb, dyn_rb, KNOWN, safe_set);
            PROC(CmdEndRendering)(cb);
            struct hk_cs *r1_rb = last_render(cmd);

            const VkRenderingAttachmentInfo d2_c = {
               .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
               .imageView = color_b.view,
               .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
               .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
               .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            };
            const VkRenderingAttachmentInfo d2_z = {
               .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
               .imageView = depth_rb.view,
               .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
               .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
               .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            };
            const VkRenderingInfo d2_rp = {
               .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
               .renderArea = {.extent = {SIZE, SIZE}},
               .layerCount = 1,
               .colorAttachmentCount = 1,
               .pColorAttachments = &d2_c,
               .pDepthAttachment = &d2_z,
            };
            PROC(CmdBeginRendering)(cb, &d2_rp);
            const bool merged_deferred_color =
               cmd->current_cs.gfx == r1_rb &&
               cmd->state.gfx.render.deferred_color_mask != 0;
            if (mode == 2)
               draw(cb, dyn_rb_uab, UNKNOWN, uab_set);
            else
               draw(cb, dyn_rb, KNOWN, safe_set);
            PROC(CmdEndRendering)(cb);
            struct hk_cs *r2_rb = last_render(cmd);

            for (unsigned i = 0; i < 2; ++i) {
               const VkRenderingAttachmentInfo gatt = {
                  .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                  .imageView = rts[i].view,
                  .imageLayout = mode > 0 ? VK_IMAGE_LAYOUT_GENERAL
                                          : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                  .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
                  .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
               };
               const VkRenderingInfo grp = {
                  .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                  .renderArea = {.extent = {SIZE, SIZE}},
                  .layerCount = 1,
                  .colorAttachmentCount = 1,
                  .pColorAttachments = &gatt,
               };
               PROC(CmdBeginRendering)(cb, &grp);
               draw(cb, dyn_color, KNOWN, safe_set);
               PROC(CmdEndRendering)(cb);
            }
            CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
            if (carry_active && color_comp) {
               CHECK(merged_deferred_color);
               CHECK(r1_rb && r2_rb && r1_rb != r2_rb);
               CHECK(count_streams_of_type(cmd, HK_CS_VDM) ==
                     (mode == 2 ? 5u : 4u));
               CHECK(count_streams_of_type(cmd, HK_CS_CDM) == 0);
            }
            PROC(FreeCommandBuffers)(device, pool, 1, &cb);
         }
         PROC(DestroyPipeline)(device, dyn_rb, NULL);
         PROC(DestroyPipeline)(device, dyn_rb_uab, NULL);
         destroy_target(&color_b);
         destroy_target(&depth_rb);
      }

      printf("%s carry non_att_visible preserves superset, resolve-fold, dual-store, and rollback\n",
             carry_active ? "ok  " : "skip");
   }

   PROC(DestroyPipeline)(device, dyn_color, NULL);
   PROC(DestroyPipeline)(device, dyn_color_uab, NULL);
   destroy_target(&safe_src);
   for (unsigned i = 0; i < ARRAY_SIZE(rts); ++i)
      destroy_target(&rts[i]);
}

static void
record_att_only_barrier(VkCommandBuffer cb)
{
   /* Exact attachment-only cross-CB barrier shape (EARLY/LATE FRAG + COLOR_ATT
    * -> same, zero vertex dstStage). */
   const VkMemoryBarrier2 bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
   };
   PROC(CmdPipelineBarrier2)(cb, &(VkDependencyInfo){
                                    .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                    .memoryBarrierCount = 1,
                                    .pMemoryBarriers = &bar,
                                 });
}

static void
record_empty_u32_clear(VkCommandBuffer cb, const struct target *t,
                       uint32_t value)
{
   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = t->view,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue = {.color = {.uint32 = {value, 0, 0, 1}}},
   };
   const VkRenderingInfo rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.extent = {SIZE, SIZE}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   PROC(CmdBeginRendering)(cb, &rp);
   PROC(CmdEndRendering)(cb);
}

static void
record_load_draw_pass(VkCommandBuffer cb, const struct target *t,
                      uint32_t area_w, uint32_t area_h)
{
   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = t->view,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.extent = {area_w, area_h}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   PROC(CmdBeginRendering)(cb, &rp);
   draw(cb, binds[KNOWN].pipeline, KNOWN, source_sets[KNOWN]);
   PROC(CmdEndRendering)(cb);
}

static void
resolve_pair(struct hk_queue *q, bool ordered, VkCommandBuffer cb1,
             VkCommandBuffer cb2)
{
   memset(q, 0, sizeof(*q));
   q->vk.base.device = &dev->vk;
   q->sync.exact_prior = true;
   q->sync.load_hazard_frag = ordered;
   q->drm.timeline_value = 1;
   struct hk_cmd_buffer *cbs[2] = {
      hk_cmd_buffer_from_handle(cb1),
      hk_cmd_buffer_from_handle(cb2),
   };
   CHECK(hk_sync_resolve_submit(q, cbs, 2, false, false, 0, NULL));
}

static void
check_cross_cb_deferred_clear_ta_split(VkCommandPool pool)
{
   if (!agx_chip_agx3_path(dev->dev.chip))
      return;

   const bool saved_load_hazard_frag = dev->load_hazard_frag;
   struct hk_queue *q = calloc(1, sizeof(*q));
   CHECK(q != NULL);

   /* Uncompressed R32_UINT and RGBA8 targets plus a compressed RGBA8 target. */
   dev->dev.debug |= AGX_DBG_NOCOMPRESS;
   struct target uncomp_r32 = create_custom_target(
      VK_FORMAT_R32_UINT, VK_IMAGE_ASPECT_COLOR_BIT, SIZE, SIZE,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
         VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
   struct target uncomp_rgba8 = create_custom_target(
      VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, SIZE, SIZE,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
   dev->dev.debug &= ~AGX_DBG_NOCOMPRESS;
   struct target comp_rt = create_custom_target(
      VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, SIZE, SIZE,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
   CHECK(!hk_image_from_handle(uncomp_r32.image)->planes[0].layout.compressed);
   CHECK(!hk_image_from_handle(uncomp_rgba8.image)->planes[0].layout.compressed);

   /* D3D12-style transient heap: two ALIAS_BIT images sharing one memory with
    * no VkBuffer bound to it. */
   struct target alias_img1 = {0}, alias_img2 = {0};
   VkDeviceMemory alias_mem = VK_NULL_HANDLE;
   {
      dev->dev.debug |= AGX_DBG_NOCOMPRESS;
      const VkImageCreateInfo ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .flags = VK_IMAGE_CREATE_ALIAS_BIT,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R32_UINT,
         .extent = {SIZE, SIZE, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_STORAGE_BIT,
      };
      CHECK(PROC(CreateImage)(device, &ici, NULL, &alias_img1.image) ==
            VK_SUCCESS);
      CHECK(PROC(CreateImage)(device, &ici, NULL, &alias_img2.image) ==
            VK_SUCCESS);
      dev->dev.debug &= ~AGX_DBG_NOCOMPRESS;
      VkMemoryRequirements req;
      PROC(GetImageMemoryRequirements)(device, alias_img1.image, &req);
      alias_mem = allocate(req.size, req.memoryTypeBits, 0);
      CHECK(PROC(BindImageMemory)(device, alias_img1.image, alias_mem, 0) ==
            VK_SUCCESS);
      CHECK(PROC(BindImageMemory)(device, alias_img2.image, alias_mem, 0) ==
            VK_SUCCESS);
      const VkImageViewCreateInfo ivci1 = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = alias_img1.image,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_R32_UINT,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      CHECK(PROC(CreateImageView)(device, &ivci1, NULL, &alias_img1.view) ==
            VK_SUCCESS);
      VkImageViewCreateInfo ivci2 = ivci1;
      ivci2.image = alias_img2.image;
      CHECK(PROC(CreateImageView)(device, &ivci2, NULL, &alias_img2.view) ==
            VK_SUCCESS);
   }

   /* ALIAS_BIT image sharing memory with a VkBuffer before recording. */
   struct target buf_alias_img = {0};
   VkBuffer buf_alias_buf = VK_NULL_HANDLE;
   VkDeviceMemory buf_alias_mem = VK_NULL_HANDLE;
   {
      dev->dev.debug |= AGX_DBG_NOCOMPRESS;
      const VkImageCreateInfo ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .flags = VK_IMAGE_CREATE_ALIAS_BIT,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R32_UINT,
         .extent = {SIZE, SIZE, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_STORAGE_BIT,
      };
      CHECK(PROC(CreateImage)(device, &ici, NULL, &buf_alias_img.image) ==
            VK_SUCCESS);
      dev->dev.debug &= ~AGX_DBG_NOCOMPRESS;
      const VkBufferCreateInfo bci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = 4096,
         .usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
      };
      CHECK(PROC(CreateBuffer)(device, &bci, NULL, &buf_alias_buf) ==
            VK_SUCCESS);
      VkMemoryRequirements ireq, breq;
      PROC(GetImageMemoryRequirements)(device, buf_alias_img.image, &ireq);
      PROC(GetBufferMemoryRequirements)(device, buf_alias_buf, &breq);
      const uint32_t bits = ireq.memoryTypeBits & breq.memoryTypeBits;
      CHECK(bits != 0);
      buf_alias_mem = allocate(MAX2(ireq.size, breq.size), bits, 0);
      CHECK(PROC(BindImageMemory)(device, buf_alias_img.image, buf_alias_mem,
                                  0) == VK_SUCCESS);
      CHECK(PROC(BindBufferMemory)(device, buf_alias_buf, buf_alias_mem, 0) ==
            VK_SUCCESS);
      const VkImageViewCreateInfo ivci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = buf_alias_img.image,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_R32_UINT,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      CHECK(PROC(CreateImageView)(device, &ivci, NULL, &buf_alias_img.view) ==
            VK_SUCCESS);
   }

   /* ALIAS_BIT image whose memory receives a VkBuffer bind after recording
    * (exercises submit-time alias_mem_stale fallback). */
   struct target post_alias_img = {0};
   VkBuffer post_alias_buf = VK_NULL_HANDLE;
   VkDeviceMemory post_alias_mem = VK_NULL_HANDLE;
   {
      dev->dev.debug |= AGX_DBG_NOCOMPRESS;
      const VkImageCreateInfo ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .flags = VK_IMAGE_CREATE_ALIAS_BIT,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R32_UINT,
         .extent = {SIZE, SIZE, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_STORAGE_BIT,
      };
      CHECK(PROC(CreateImage)(device, &ici, NULL, &post_alias_img.image) ==
            VK_SUCCESS);
      dev->dev.debug &= ~AGX_DBG_NOCOMPRESS;
      const VkBufferCreateInfo bci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = 4096,
         .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
      };
      CHECK(PROC(CreateBuffer)(device, &bci, NULL, &post_alias_buf) ==
            VK_SUCCESS);
      VkMemoryRequirements ireq, breq;
      PROC(GetImageMemoryRequirements)(device, post_alias_img.image, &ireq);
      PROC(GetBufferMemoryRequirements)(device, post_alias_buf, &breq);
      const uint32_t bits = ireq.memoryTypeBits & breq.memoryTypeBits;
      CHECK(bits != 0);
      post_alias_mem = allocate(MAX2(ireq.size, breq.size), bits, 0);
      CHECK(PROC(BindImageMemory)(device, post_alias_img.image, post_alias_mem,
                                  0) == VK_SUCCESS);
      const VkImageViewCreateInfo ivci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = post_alias_img.image,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_R32_UINT,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      CHECK(PROC(CreateImageView)(device, &ivci, NULL, &post_alias_img.view) ==
            VK_SUCCESS);
   }

   const VkBufferCreateInfo dummy_bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = (VkDeviceSize)SIZE * SIZE * 4,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
   };
   VkBuffer dummy_buf = VK_NULL_HANDLE;
   CHECK(PROC(CreateBuffer)(device, &dummy_bci, NULL, &dummy_buf) == VK_SUCCESS);
   VkMemoryRequirements dummy_req;
   PROC(GetBufferMemoryRequirements)(device, dummy_buf, &dummy_req);
   VkDeviceMemory dummy_mem =
      allocate(dummy_req.size, dummy_req.memoryTypeBits, 0);
   CHECK(PROC(BindBufferMemory)(device, dummy_buf, dummy_mem, 0) == VK_SUCCESS);

   VkQueryPool qp = VK_NULL_HANDLE;
   const VkQueryPoolCreateInfo qpci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_TIMESTAMP,
      .queryCount = 2,
   };
   CHECK(PROC(CreateQueryPool)(device, &qpci, NULL, &qp) == VK_SUCCESS);

   /* 1. Positive (apibar=COLOR/DEPTH->COLOR/DEPTH, zero vertex dstStage):
    * cb1 clears uncompressed R32_UINT via empty RP -> kept VDM, 0 CDM fills,
    * hk_cclear layer recorded. cb2 loads it after attachment-only barrier ->
    * TA||3D split in both single-submit and cross-submit resolves. */
   {
      dev->load_hazard_frag = true;
      VkCommandBuffer cb1 = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd1, cb1);
      record_empty_u32_clear(cb1, &uncomp_r32, 7);
      CHECK(PROC(EndCommandBuffer)(cb1) == VK_SUCCESS);
      CHECK(count_streams_of_type(cmd1, HK_CS_VDM) == 1);
      CHECK(count_streams_of_type(cmd1, HK_CS_CDM) == 0);
      CHECK(cmd1->cclear.layer_count == 1);
      struct hk_cs *v1 = last_render(cmd1);
      CHECK(v1 && v1->cr.process_empty_tiles);

      VkCommandBuffer cb2 = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd2, cb2);
      record_att_only_barrier(cb2);
      record_load_draw_pass(cb2, &uncomp_r32, SIZE, SIZE);
      CHECK(PROC(EndCommandBuffer)(cb2) == VK_SUCCESS);
      struct hk_cs *r2 = last_render(cmd2);
      CHECK(r2 != NULL);

      resolve_pair(q, true, cb1, cb2);
      CHECK(r2->sync.resolved.ta_split);
      CHECK(r2->sync.resolved.barrier[HK_SYNC_VDM] == v1->sync.resolved.index);
      CHECK(r2->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
            DRM_ASAHI_BARRIER_NONE);
      CHECK(r2->sync.resolved.prior_ta[HK_SYNC_VDM] == 0);
      CHECK(r2->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);
      CHECK(r2->sync.resolved.barrier_ta[HK_SYNC_CDM] ==
            DRM_ASAHI_BARRIER_NONE);

      /* Separate submits: cb1 in submit 1, cb2 in submit 2. */
      memset(q, 0, sizeof(*q));
      q->vk.base.device = &dev->vk;
      q->sync.exact_prior = true;
      q->sync.load_hazard_frag = true;
      q->drm.timeline_value = 1;
      CHECK(hk_sync_resolve_submit(q, &cmd1, 1, false, false, 0, NULL));
      q->drm.timeline_value = 2;
      CHECK(hk_sync_resolve_submit(q, &cmd2, 1, false, false, 0, NULL));
      CHECK(r2->sync.resolved.ta_split);
      CHECK(r2->sync.resolved.prior[HK_SYNC_VDM] == 1);
      CHECK(r2->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
            DRM_ASAHI_BARRIER_NONE);
      CHECK(r2->sync.resolved.prior_ta[HK_SYNC_VDM] == 0);

      PROC(FreeCommandBuffers)(device, pool, 1, &cb1);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb2);
      printf("ok   cross-CB deferred-clear VDM unlocks TA||3D with att-only barrier\n");
   }

   /* 2. Positive (no API barrier in cb2, multi-RT uncompressed clear coalesced
    * into 1 VDM): cb2 loads cleared RT -> whole-tile VDM load hazard unlocks
    * TA||3D. */
   {
      dev->load_hazard_frag = true;
      VkCommandBuffer cb1 = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd1, cb1);
      record_empty_u32_clear(cb1, &uncomp_r32, 9);
      record_empty_color_clear(cb1, &uncomp_rgba8, SIZE, SIZE, 0.5f);
      CHECK(PROC(EndCommandBuffer)(cb1) == VK_SUCCESS);
      CHECK(count_streams_of_type(cmd1, HK_CS_VDM) == 1);
      CHECK(count_streams_of_type(cmd1, HK_CS_CDM) == 0);
      struct hk_cs *v1 = last_render(cmd1);

      VkCommandBuffer cb2 = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd2, cb2);
      record_load_draw_pass(cb2, &uncomp_r32, SIZE, SIZE);
      CHECK(PROC(EndCommandBuffer)(cb2) == VK_SUCCESS);
      struct hk_cs *r2 = last_render(cmd2);

      resolve_pair(q, true, cb1, cb2);
      CHECK(r2->sync.resolved.ta_split);
      CHECK(r2->sync.resolved.barrier[HK_SYNC_VDM] == v1->sync.resolved.index);
      CHECK(r2->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
            DRM_ASAHI_BARRIER_NONE);
      CHECK(r2->sync.resolved.prior_ta[HK_SYNC_VDM] == 0);

      PROC(FreeCommandBuffers)(device, pool, 1, &cb1);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb2);
      printf("ok   cross-CB coalesced uncompressed clear VDM unlocks TA||3D without apibar\n");
   }

   /* 3. Positive (mixed compressed + uncompressed coalesced WITH an earlier
    * independent compute stream still open in cb1): prior open CDM stream
    * closes cleanly at EndCommandBuffer, clears coalesce into 1 VDM with 0
    * extra CDM fills, hk_cclear records uncomp_r32, and cb2 gets TA||3D. */
   {
      dev->load_hazard_frag = true;
      VkCommandBuffer cb1 = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd1, cb1);
      struct hk_cs *open_cdm = hk_cmd_buffer_get_cs(cmd1, true);
      CHECK(open_cdm != NULL);
      open_cdm->stats.cmds++;
      record_empty_color_clear(cb1, &comp_rt, SIZE, SIZE, 0.25f);
      record_empty_u32_clear(cb1, &uncomp_r32, 11);
      CHECK(cmd1->current_cs.cs == open_cdm);
      CHECK(PROC(EndCommandBuffer)(cb1) == VK_SUCCESS);
      CHECK(count_streams_of_type(cmd1, HK_CS_VDM) == 1);
      CHECK(count_streams_of_type(cmd1, HK_CS_CDM) == 1);
      CHECK(cmd1->cclear.layer_count == 1);
      struct hk_cs *v1 = last_render(cmd1);

      VkCommandBuffer cb2 = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd2, cb2);
      record_att_only_barrier(cb2);
      record_load_draw_pass(cb2, &uncomp_r32, SIZE, SIZE);
      CHECK(PROC(EndCommandBuffer)(cb2) == VK_SUCCESS);
      struct hk_cs *r2 = last_render(cmd2);

      resolve_pair(q, true, cb1, cb2);
      CHECK(r2->sync.resolved.ta_split);
      CHECK(r2->sync.resolved.barrier[HK_SYNC_VDM] == v1->sync.resolved.index);
      CHECK(r2->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
            DRM_ASAHI_BARRIER_NONE);
      CHECK(r2->sync.resolved.prior_ta[HK_SYNC_VDM] == 0);
      CHECK(r2->sync.resolved.barrier_ta[HK_SYNC_CDM] ==
            DRM_ASAHI_BARRIER_NONE);
      CHECK(r2->sync.resolved.prior_ta[HK_SYNC_CDM] == 0);

      PROC(FreeCommandBuffers)(device, pool, 1, &cb1);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb2);
      printf("ok   cross-CB mixed compressed+uncompressed clear coalesces behind open CDM\n");
   }

   /* 4. Positive (ALIAS_BIT image-only heap alias, no VkBuffer): still keeps
    * VDM and unlocks TA||3D in cb2. */
   {
      dev->load_hazard_frag = true;
      VkCommandBuffer cb1 = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd1, cb1);
      record_empty_u32_clear(cb1, &alias_img1, 13);
      CHECK(PROC(EndCommandBuffer)(cb1) == VK_SUCCESS);
      CHECK(count_streams_of_type(cmd1, HK_CS_VDM) == 1);
      CHECK(count_streams_of_type(cmd1, HK_CS_CDM) == 0);
      struct hk_cs *v1 = last_render(cmd1);

      VkCommandBuffer cb2 = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd2, cb2);
      record_att_only_barrier(cb2);
      record_load_draw_pass(cb2, &alias_img1, SIZE, SIZE);
      CHECK(PROC(EndCommandBuffer)(cb2) == VK_SUCCESS);
      struct hk_cs *r2 = last_render(cmd2);

      resolve_pair(q, true, cb1, cb2);
      CHECK(r2->sync.resolved.ta_split);
      CHECK(r2->sync.resolved.barrier[HK_SYNC_VDM] == v1->sync.resolved.index);
      CHECK(r2->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
            DRM_ASAHI_BARRIER_NONE);
      CHECK(r2->sync.resolved.prior_ta[HK_SYNC_VDM] == 0);

      PROC(FreeCommandBuffers)(device, pool, 1, &cb1);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb2);
      printf("ok   cross-CB ALIAS_BIT image-only heap alias unlocks TA||3D\n");
   }

   /* 5. Negative (!ORDERED_PARTIAL_RENDERS): uncompressed clear VDM drops back
    * to CDM fill and cb2 stays serialized (ta_split == false). */
   {
      dev->load_hazard_frag = false;
      VkCommandBuffer cb1 = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd1, cb1);
      record_empty_u32_clear(cb1, &uncomp_r32, 7);
      CHECK(PROC(EndCommandBuffer)(cb1) == VK_SUCCESS);
      CHECK(count_streams_of_type(cmd1, HK_CS_VDM) == 0);
      CHECK(count_streams_of_type(cmd1, HK_CS_CDM) >= 1);

      VkCommandBuffer cb2 = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd2, cb2);
      record_att_only_barrier(cb2);
      record_load_draw_pass(cb2, &uncomp_r32, SIZE, SIZE);
      CHECK(PROC(EndCommandBuffer)(cb2) == VK_SUCCESS);
      struct hk_cs *r2 = last_render(cmd2);

      resolve_pair(q, false, cb1, cb2);
      CHECK(!r2->sync.resolved.ta_split);

      PROC(FreeCommandBuffers)(device, pool, 1, &cb1);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb2);
      printf("ok   cross-CB !ORDERED_PARTIAL_RENDERS drops to CDM fill and serializes\n");
   }

   /* 6a. Non-aliased COLOR_ATTACHMENT_OPTIMAL clear across a global memory
    * barrier without a layout transition stays attachment-only and keeps its
    * VDM at EndCommandBuffer(). */
   {
      dev->load_hazard_frag = true;
      VkCommandBuffer cb1 = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd1, cb1);
      record_empty_u32_clear(cb1, &uncomp_r32, 7);
      const VkMemoryBarrier2 to_cs = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      PROC(CmdPipelineBarrier2)(
         cb1, &(VkDependencyInfo){
                 .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                 .memoryBarrierCount = 1,
                 .pMemoryBarriers = &to_cs,
              });
      CHECK(cmd1->state.deferred_clear_count == 1);
      CHECK(!cmd1->state.deferred_clear[0].non_att_visible);
      CHECK(PROC(EndCommandBuffer)(cb1) == VK_SUCCESS);
      CHECK(count_streams_of_type(cmd1, HK_CS_VDM) == 1);
      CHECK(count_streams_of_type(cmd1, HK_CS_CDM) == 0);

      PROC(FreeCommandBuffers)(device, pool, 1, &cb1);
      printf("ok   cross-CB global barrier on non-aliased attachment-only clear keeps VDM\n");
   }

   /* 6b. Negative (layout-exposing non_att_visible barrier in cb1): marks
    * non_att_visible, drops VDM to CDM fill at EndCommandBuffer(), and
    * serializes cb2. */
   {
      dev->load_hazard_frag = true;
      VkCommandBuffer cb1 = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd1, cb1);
      record_empty_u32_clear(cb1, &uncomp_r32, 7);
      const VkImageMemoryBarrier2 to_cs = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = uncomp_r32.image,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      PROC(CmdPipelineBarrier2)(
         cb1, &(VkDependencyInfo){
                 .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                 .imageMemoryBarrierCount = 1,
                 .pImageMemoryBarriers = &to_cs,
              });
      CHECK(cmd1->state.deferred_clear_count == 1);
      CHECK(cmd1->state.deferred_clear[0].non_att_visible);
      CHECK(PROC(EndCommandBuffer)(cb1) == VK_SUCCESS);
      CHECK(count_streams_of_type(cmd1, HK_CS_VDM) == 0);
      CHECK(count_streams_of_type(cmd1, HK_CS_CDM) >= 1);

      VkCommandBuffer cb2 = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd2, cb2);
      record_load_draw_pass(cb2, &uncomp_r32, SIZE, SIZE);
      CHECK(PROC(EndCommandBuffer)(cb2) == VK_SUCCESS);
      struct hk_cs *r2 = last_render(cmd2);

      resolve_pair(q, true, cb1, cb2);
      CHECK(!r2->sync.resolved.ta_split);

      PROC(FreeCommandBuffers)(device, pool, 1, &cb1);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb2);
      printf("ok   cross-CB non_att_visible barrier in cb1 drops VDM and serializes\n");
   }

   /* 7. Negative (vertex-shader read barrier and transfer read barrier in
    * cb2): both wait strictly on cb1's kept clear VDM. */
   {
      dev->load_hazard_frag = true;
      VkCommandBuffer cb1 = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd1, cb1);
      record_empty_u32_clear(cb1, &uncomp_r32, 7);
      CHECK(PROC(EndCommandBuffer)(cb1) == VK_SUCCESS);
      CHECK(count_streams_of_type(cmd1, HK_CS_VDM) == 1);
      struct hk_cs *v1 = last_render(cmd1);

      VkCommandBuffer cb2_vtx = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd2_vtx, cb2_vtx);
      const VkMemoryBarrier2 to_vtx = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
      };
      PROC(CmdPipelineBarrier2)(
         cb2_vtx, &(VkDependencyInfo){
                     .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                     .memoryBarrierCount = 1,
                     .pMemoryBarriers = &to_vtx,
                  });
      {
         const VkRenderingAttachmentInfo att_vtx = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = uncomp_r32.view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         const VkRenderingInfo rp_vtx = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {.extent = {SIZE, SIZE}},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &att_vtx,
         };
         PROC(CmdBeginRendering)(cb2_vtx, &rp_vtx);
         draw(cb2_vtx, binds[KNOWN].pipeline, KNOWN, source_sets[KNOWN]);
         hk_sync_vertex_images(cmd2_vtx, cmd2_vtx->current_cs.gfx);
         PROC(CmdEndRendering)(cb2_vtx);
      }
      CHECK(PROC(EndCommandBuffer)(cb2_vtx) == VK_SUCCESS);
      struct hk_cs *r2_vtx = last_render(cmd2_vtx);

      resolve_pair(q, true, cb1, cb2_vtx);
      CHECK(!r2_vtx->sync.resolved.ta_split);
      CHECK(r2_vtx->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
            v1->sync.resolved.index);

      VkCommandBuffer cb2_xfer = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd2_xfer, cb2_xfer);
      const VkMemoryBarrier2 to_xfer = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
         .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
      };
      PROC(CmdPipelineBarrier2)(
         cb2_xfer, &(VkDependencyInfo){
                      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                      .memoryBarrierCount = 1,
                      .pMemoryBarriers = &to_xfer,
                   });
      const VkBufferImageCopy region = {
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {16, 16, 1},
      };
      PROC(CmdCopyImageToBuffer)(cb2_xfer, uncomp_r32.image,
                                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                 dummy_buf, 1, &region);
      CHECK(PROC(EndCommandBuffer)(cb2_xfer) == VK_SUCCESS);
      struct hk_cs *copy_cs = NULL;
      list_for_each_entry(struct hk_cs, it, &cmd2_xfer->control_streams, node) {
         if (it->type == HK_CS_CDM) {
            copy_cs = it;
            break;
         }
      }
      CHECK(copy_cs != NULL);

      resolve_pair(q, true, cb1, cb2_xfer);
      CHECK(copy_cs->sync.resolved.barrier[HK_SYNC_VDM] ==
            v1->sync.resolved.index);

      PROC(FreeCommandBuffers)(device, pool, 1, &cb1);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb2_vtx);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb2_xfer);
      printf("ok   cross-CB vertex/transfer read barriers in cb2 stay strictly ordered\n");
   }

   /* 8. Negative (partial non-tile-aligned renderArea in cb2): must not split
    * TA/3D across partial tile hazards. */
   {
      dev->load_hazard_frag = true;
      VkCommandBuffer cb1 = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd1, cb1);
      record_empty_u32_clear(cb1, &uncomp_r32, 7);
      CHECK(PROC(EndCommandBuffer)(cb1) == VK_SUCCESS);
      struct hk_cs *v1 = last_render(cmd1);

      VkCommandBuffer cb2 = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd2, cb2);
      record_att_only_barrier(cb2);
      record_load_draw_pass(cb2, &uncomp_r32, 17, 17);
      CHECK(PROC(EndCommandBuffer)(cb2) == VK_SUCCESS);
      struct hk_cs *r2 = last_render(cmd2);

      resolve_pair(q, true, cb1, cb2);
      CHECK(!r2->sync.resolved.ta_split);
      CHECK(r2->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
            v1->sync.resolved.index);

      PROC(FreeCommandBuffers)(device, pool, 1, &cb1);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb2);
      printf("ok   cross-CB partial renderArea in cb2 keeps full VDM wait\n");
   }

   /* 9. Negative (timestamp query on clear-only RP in cb1): VDM keeps its
    * timestamp intact without being deferred away. */
   {
      dev->load_hazard_frag = true;
      VkCommandBuffer cb1 = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd1, cb1);
      PROC(CmdResetQueryPool)(cb1, qp, 0, 1);
      const VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = uncomp_r32.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = {.color = {.uint32 = {7, 0, 0, 1}}},
      };
      const VkRenderingInfo rp = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      PROC(CmdBeginRendering)(cb1, &rp);
      PROC(CmdWriteTimestamp2)(cb1, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp,
                               0);
      PROC(CmdEndRendering)(cb1);
      CHECK(PROC(EndCommandBuffer)(cb1) == VK_SUCCESS);
      CHECK(count_streams_of_type(cmd1, HK_CS_VDM) == 1);
      struct hk_cs *v1 = last_render(cmd1);
      CHECK(v1 && (v1->timestamp.start.handle || v1->timestamp.end.handle));

      PROC(FreeCommandBuffers)(device, pool, 1, &cb1);
      printf("ok   cross-CB timestamp query on clear-only RP stays intact\n");
   }

   /* 10. Negative (buffer-aliased image before record AND post-record buffer
    * bind triggering submit-time alias_att_bloom_stale): both force TA
    * serialization against a disjoint vertex-stage image read. */
   {
      dev->load_hazard_frag = true;
      VkCommandBuffer cb1 = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd1, cb1);
      record_empty_u32_clear(cb1, &buf_alias_img, 7);
      CHECK(PROC(EndCommandBuffer)(cb1) == VK_SUCCESS);
      struct hk_cs *v1 = last_render(cmd1);
      CHECK(v1 != NULL);
      CHECK(v1->sync.att_bloom == UINT64_MAX);

      VkCommandBuffer cb2 = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd2, cb2);
      const VkMemoryBarrier2 to_vs = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      PROC(CmdPipelineBarrier2)(
         cb2, &(VkDependencyInfo){
                 .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                 .memoryBarrierCount = 1,
                 .pMemoryBarriers = &to_vs,
              });
      const VkRenderingAttachmentInfo att_buf = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = buf_alias_img.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rp_buf = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att_buf,
      };
      PROC(CmdBeginRendering)(cb2, &rp_buf);
      draw(cb2, binds[KNOWN].pipeline, KNOWN, source_sets[KNOWN]);
      CHECK(cmd2->current_cs.gfx != NULL);
      hk_sync_vertex_images_bloom(cmd2, cmd2->current_cs.gfx, 1ull);
      PROC(CmdEndRendering)(cb2);
      CHECK(PROC(EndCommandBuffer)(cb2) == VK_SUCCESS);
      struct hk_cs *r2 = last_render(cmd2);

      resolve_pair(q, true, cb1, cb2);
      CHECK(!r2->sync.resolved.ta_split);
      CHECK(r2->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
            v1->sync.resolved.index);

      PROC(FreeCommandBuffers)(device, pool, 1, &cb1);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb2);

      /* Post-record buffer bind onto post_alias_mem bumps image_va_alias_gen
       * so submit-time alias_att_bloom_stale upgrades the kept clear VDM's
       * bloom to UINT64_MAX and forces full VDM TA serialization. */
      cb1 = begin_command_buffer(pool);
      cmd1 = hk_cmd_buffer_from_handle(cb1);
      record_empty_u32_clear(cb1, &post_alias_img, 7);
      CHECK(PROC(EndCommandBuffer)(cb1) == VK_SUCCESS);
      v1 = last_render(cmd1);
      CHECK(v1 != NULL);
      CHECK(v1->sync.att_bloom != UINT64_MAX);
      CHECK(cmd1->sync.used_alias_att_bloom);

      uint64_t disjoint_bloom = 1ull;
      while (v1->sync.att_bloom & disjoint_bloom)
         disjoint_bloom <<= 1;

      cb2 = begin_command_buffer(pool);
      cmd2 = hk_cmd_buffer_from_handle(cb2);
      PROC(CmdPipelineBarrier2)(
         cb2, &(VkDependencyInfo){
                 .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                 .memoryBarrierCount = 1,
                 .pMemoryBarriers = &to_vs,
              });
      const VkRenderingAttachmentInfo att_post = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = post_alias_img.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rp_post = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att_post,
      };
      PROC(CmdBeginRendering)(cb2, &rp_post);
      draw(cb2, binds[KNOWN].pipeline, KNOWN, source_sets[KNOWN]);
      CHECK(cmd2->current_cs.gfx != NULL);
      hk_sync_vertex_images_bloom(cmd2, cmd2->current_cs.gfx, disjoint_bloom);
      PROC(CmdEndRendering)(cb2);
      CHECK(PROC(EndCommandBuffer)(cb2) == VK_SUCCESS);
      r2 = last_render(cmd2);

      /* Before late buffer bind, disjoint VS image read splits TA cleanly. */
      resolve_pair(q, true, cb1, cb2);
      CHECK(r2->sync.resolved.ta_split);
      CHECK(r2->sync.resolved.barrier[HK_SYNC_VDM] == v1->sync.resolved.index);
      CHECK(r2->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
            DRM_ASAHI_BARRIER_NONE);

      /* After late buffer bind, alias_att_bloom_stale forces TA wait. */
      CHECK(PROC(BindBufferMemory)(device, post_alias_buf, post_alias_mem, 0) ==
            VK_SUCCESS);
      resolve_pair(q, true, cb1, cb2);
      CHECK(!r2->sync.resolved.ta_split);
      CHECK(r2->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
            v1->sync.resolved.index);

      PROC(FreeCommandBuffers)(device, pool, 1, &cb1);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb2);
      printf("ok   cross-CB buffer-aliased image (pre and post record) stays serialized\n");
   }

   /* 11. Non-tail kept clear VDM followed by a disjoint draw pass in cb1:
    * VDM stays for TA||3D with zero fills, and hk_cclear keeps tracking the
    * untainted clear across the disjoint pass. */
   {
      dev->load_hazard_frag = true;
      VkCommandBuffer cb1 = begin_command_buffer(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd1, cb1);
      record_empty_u32_clear(cb1, &uncomp_r32, 7);
      begin_render(cb1, &other, VK_IMAGE_LAYOUT_GENERAL);
      draw(cb1, binds[KNOWN].pipeline, KNOWN, source_sets[KNOWN]);
      PROC(CmdEndRendering)(cb1);
      CHECK(PROC(EndCommandBuffer)(cb1) == VK_SUCCESS);
      CHECK(count_streams_of_type(cmd1, HK_CS_VDM) == 2);
      CHECK(count_streams_of_type(cmd1, HK_CS_CDM) == 0);
      CHECK(cmd1->cclear.layer_count == 1);

      PROC(FreeCommandBuffers)(device, pool, 1, &cb1);
      printf("ok   cross-CB non-tail kept clear VDM stays VDM and preserves hk_cclear\n");
   }

   dev->load_hazard_frag = saved_load_hazard_frag;
   free(q);
   PROC(DestroyQueryPool)(device, qp, NULL);
   PROC(DestroyBuffer)(device, dummy_buf, NULL);
   PROC(FreeMemory)(device, dummy_mem, NULL);
   PROC(DestroyImageView)(device, post_alias_img.view, NULL);
   PROC(DestroyImage)(device, post_alias_img.image, NULL);
   PROC(DestroyBuffer)(device, post_alias_buf, NULL);
   PROC(FreeMemory)(device, post_alias_mem, NULL);
   PROC(DestroyImageView)(device, buf_alias_img.view, NULL);
   PROC(DestroyImage)(device, buf_alias_img.image, NULL);
   PROC(DestroyBuffer)(device, buf_alias_buf, NULL);
   PROC(FreeMemory)(device, buf_alias_mem, NULL);
   PROC(DestroyImageView)(device, alias_img1.view, NULL);
   PROC(DestroyImageView)(device, alias_img2.view, NULL);
   PROC(DestroyImage)(device, alias_img1.image, NULL);
   PROC(DestroyImage)(device, alias_img2.image, NULL);
   PROC(FreeMemory)(device, alias_mem, NULL);
   destroy_target(&comp_rt);
   destroy_target(&uncomp_rgba8);
   destroy_target(&uncomp_r32);
}

int
main(void)
{
   /* Keep what was printed if the driver crashes. */
   setvbuf(stdout, NULL, _IOLBF, 0);

   PFN_vkGetInstanceProcAddr gipa = vk_icdGetInstanceProcAddr;
   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(create_instance(&instance_info, NULL, &instance) == VK_SUCCESS);
#define IPROC(name) ((PFN_vk##name)gipa(instance, "vk" #name))
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >=
            VK_SUCCESS &&
         count == 1);

   VkPhysicalDeviceDescriptorBufferFeaturesEXT descriptor_buffer_features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
   };
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &descriptor_buffer_features,
   };
   IPROC(GetPhysicalDeviceFeatures2)(pdev, &features);
   descriptor_buffer.supported = descriptor_buffer_features.descriptorBuffer;
   descriptor_buffer_features = (VkPhysicalDeviceDescriptorBufferFeaturesEXT){
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
      .descriptorBuffer = VK_TRUE,
   };
   VkPhysicalDeviceDescriptorBufferPropertiesEXT descriptor_buffer_props = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT,
   };
   VkPhysicalDeviceProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &descriptor_buffer_props,
   };
   IPROC(GetPhysicalDeviceProperties2)(pdev, &props);

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = descriptor_buffer.supported ? &descriptor_buffer_features : NULL,
      .descriptorBindingSampledImageUpdateAfterBind = VK_TRUE,
      .bufferDeviceAddress = descriptor_buffer.supported,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &f12,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const char *extension = VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME;
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
      .enabledExtensionCount = descriptor_buffer.supported ? 1 : 0,
      .ppEnabledExtensionNames = &extension,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);

   const VkSamplerCreateInfo sampler_info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
   };
   VkSampler sampler;
   CHECK(PROC(CreateSampler)(device, &sampler_info, NULL, &sampler) ==
         VK_SUCCESS);
   source = create_target(COLOR, VK_SAMPLE_COUNT_1_BIT);
   other = create_target(COLOR, VK_SAMPLE_COUNT_1_BIT);
   between = create_target(COLOR, VK_SAMPLE_COUNT_1_BIT);

   VkShaderModule vs =
      shader_module(hk_fs2cs_order_vert, sizeof(hk_fs2cs_order_vert));
   VkShaderModule fs =
      shader_module(hk_fs2cs_order_frag, sizeof(hk_fs2cs_order_frag));
   for (enum reads i = 0; i < NUM_READS; ++i) {
      if (i == BUFFER && !descriptor_buffer.supported)
         continue;
      create_binds(i, vs, fs);
      if (i != BUFFER)
         source_sets[i] = create_set(i, sampler, &source);
   }
   for (enum kind i = 0; i < NUM_KINDS; ++i)
      create_objects(i, sampler, vs, fs);
   VkShaderModule discard_fs = shader_module(
      hk_render_pass_clear_order_frag, sizeof(hk_render_pass_clear_order_frag));
   VkShaderModule buffer_discard_fs =
      shader_module(hk_render_pass_clear_order_buffer_frag,
                    sizeof(hk_render_pass_clear_order_buffer_frag));
   create_added_color_objects(sampler, vs, fs, discard_fs, buffer_discard_fs);
   if (descriptor_buffer.supported) {
      create_descriptor_buffer(
         descriptor_buffer_props.combinedImageSamplerDescriptorSize, sampler,
         &objects[COLOR].w);
   }

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool pool;
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);

   printf("%s\n", agx_chip_name(dev->dev.chip));
   const bool load_hazard_frag = dev->load_hazard_frag;
   for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i) {
      check(pool, &tests[i], false);
      check(pool, &tests[i], true);
   }
   dev->load_hazard_frag = load_hazard_frag;
   for (unsigned i = 0; i < ARRAY_SIZE(added_color_tests); ++i)
      check_added_color(pool, &added_color_tests[i]);
   check_lazy_general_clear_and_carried_zs(pool, sampler, vs, fs);
   check_coalesce_empty_clear_vdms(pool);
   check_carry_non_att_visible_clears(pool, sampler, vs, fs, discard_fs);
   check_cross_cb_deferred_clear_ta_split(pool);

   PROC(DestroyCommandPool)(device, pool, NULL);
   for (enum kind i = 0; i < NUM_KINDS; ++i) {
      PROC(DestroyPipeline)(device, objects[i].pipeline, NULL);
      PROC(DestroyPipeline)(device, objects[i].pipeline_with_more, NULL);
      for (unsigned j = 0; j < 2; ++j) {
         PROC(DestroyFramebuffer)(device, objects[i].framebuffers[j], NULL);
         PROC(DestroyFramebuffer)(device, objects[i].framebuffers_with_more[j],
                                  NULL);
      }
      PROC(DestroyRenderPass)(device, objects[i].load, NULL);
      PROC(DestroyRenderPass)(device, objects[i].load_with_more, NULL);
      destroy_target(&objects[i].more);
      for (enum transition j = 0; j < NUM_TRANSITIONS; ++j)
         PROC(DestroyRenderPass)(device, objects[i].passes[j], NULL);
      destroy_target(&objects[i].w);
      destroy_target(&objects[i].y);
      if (i == RESOLVE)
         destroy_target(&objects[i].multisampled);
   }
   for (enum reads i = 0; i < NUM_READS; ++i) {
      PROC(DestroyPipeline)(device, depth_only_pipelines[i][false], NULL);
      PROC(DestroyPipeline)(device, depth_only_pipelines[i][true], NULL);
      PROC(DestroyPipeline)(device, add_color_pipelines[i], NULL);
      PROC(DestroyPipeline)(device, binds[i].pipeline, NULL);
      PROC(DestroyPipelineLayout)(device, binds[i].layout, NULL);
      PROC(DestroyDescriptorPool)(device, binds[i].pool, NULL);
      PROC(DestroyDescriptorSetLayout)(device, binds[i].set_layout, NULL);
   }
   PROC(DestroyShaderModule)(device, vs, NULL);
   PROC(DestroyShaderModule)(device, fs, NULL);
   PROC(DestroyShaderModule)(device, discard_fs, NULL);
   PROC(DestroyShaderModule)(device, buffer_discard_fs, NULL);
   destroy_target(&source);
   destroy_target(&other);
   destroy_target(&between);
   for (enum added_by i = 0; i < NUM_ADDED_BY; ++i)
      PROC(DestroyRenderPass)(device, add_color_passes[i], NULL);
   PROC(DestroyFramebuffer)(device, depth_only_framebuffer, NULL);
   PROC(DestroyPipeline)(device, depth_only_buffer_pipeline, NULL);
   for (enum cleared i = 0; i < NUM_CLEARED; ++i) {
      PROC(DestroyFramebuffer)(device, cleared[i].framebuffer, NULL);
      PROC(DestroyBuffer)(device, cleared[i].shared_buffer, NULL);
      destroy_target(&cleared[i].shared_image);
      if (i != CLEAR_W)
         destroy_target(&cleared[i].target);
   }
   PROC(DestroyBuffer)(device, descriptor_buffer.buffer, NULL);
   PROC(FreeMemory)(device, descriptor_buffer.memory, NULL);
   PROC(DestroySampler)(device, sampler, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return failed;
}
