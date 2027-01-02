/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "aurora/vulkan/hk_pass_merge.h"
#include <stdio.h>
#include <stdlib.h>

static unsigned checks;
#define CHECK(x)                                                              \
   do {                                                                       \
      checks++;                                                               \
      if (!(x)) {                                                             \
         fprintf(stderr, "line %u: %s\n", __LINE__, #x);                      \
         exit(1);                                                             \
      }                                                                       \
   } while (0)

int
main(void)
{
   /* Offset UI rectangles sharing one view. The next instance can only
    * keep a mixed-area stream when it preserves all the earlier stores. */
   {
      const struct hk_pass_merge_att_desc att = {
         .iview = &checks, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE, .samples = 1,
      };
      struct hk_pass_merge_pass_desc a = {
         .area = {{4, 8}, {24, 16}}, .layer_count = 1, .color_count = 1,
         .samples = 1, .width = 128, .height = 128, .color = {att},
      };
      struct hk_pass_merge_pass_desc b = a;
      b.area = (VkRect2D){{37, 41}, {19, 17}};
      struct hk_pass_merge_subset_result res;
#define ACCEPTS() (hk_pass_merge_eval_subset(AGX_CHIP_G16G, &a, &b, &res) == NULL)
      CHECK(ACCEPTS());
      CHECK(res.active_color_mask == 1 && !res.color_eot_changed);
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17S, &a, &b, &res) != NULL);
      b.color[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
      CHECK(!ACCEPTS());
      b.color[0] = att;
      b.color[0].aliasable = true;
      CHECK(!ACCEPTS());
      b.color[0] = att;
      b.color[0].iview = &a;
      CHECK(!ACCEPTS());
      b.color[0] = att;
      b.depth = att;
      CHECK(!ACCEPTS());
      b.depth = (struct hk_pass_merge_att_desc){0};
      b.color[0].layout = VK_IMAGE_LAYOUT_GENERAL;
      CHECK(!ACCEPTS());
      b.color[0] = att;
      b.color[0].resolve_mode = VK_RESOLVE_MODE_AVERAGE_BIT;
      CHECK(!ACCEPTS());
      b = a;
      a.multiple_areas = true;
      CHECK(ACCEPTS());
      b.color[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      CHECK(!ACCEPTS());
      a.multiple_areas = false;
      CHECK(ACCEPTS());

      a.area = (VkRect2D){{0, 0}, {128, 128}};
      a.color[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
      a.whole_attachments = true;
      b.area = (VkRect2D){{0, 0}, {37, 19}};
      b.color[0] = att;
      CHECK(!ACCEPTS());
      a.owned_full_clear = true;
      CHECK(ACCEPTS());
      CHECK(!res.color_eot_changed && res.active_color_mask == 1);
      a.whole_attachments = false;
      CHECK(!ACCEPTS());
      a.whole_attachments = true;
      b.color[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      CHECK(!ACCEPTS());
      b.color[0] = att;
      b.area.extent.width = 129;
      CHECK(!ACCEPTS());
      b.area.extent.width = 37;
      b.depth = att;
      CHECK(!ACCEPTS());
      b.depth = (struct hk_pass_merge_att_desc){0};
      a.multiple_areas = true;
      CHECK(!ACCEPTS());
      a.whole_attachments = a.owned_full_clear = false;
      CHECK(!ACCEPTS());
      a.multiple_areas = false;
      CHECK(ACCEPTS());
      b.area.extent.height = 129;
      CHECK(!ACCEPTS());
      b.area.extent.height = 19;
      b.area.offset.x = 1;
      CHECK(!ACCEPTS());
      b.area.offset.x = 0;
      a.color[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      CHECK(!ACCEPTS());
#undef ACCEPTS
   }

   static const unsigned sample_counts[] = {0, 1, 2, 4, 8, 16};
   static const unsigned sample_sizes[] = {0, 4, 8, 12, 16, 32, 64};

   for (unsigned c = 0; c <= AGX_CHIP_UNKNOWN; ++c) {
      const enum agx_chip chip = (enum agx_chip)c;
      const bool supported = hk_pass_merge_supported(chip);

      CHECK(supported == (agx_chip_agx3bc_path(chip) || chip == AGX_CHIP_G18G ||
                          agx_chip_is_agx2(chip)));
      CHECK(hk_pass_merge_layout_proof_supported(chip) == supported);

      for (unsigned si = 0; si < sizeof(sample_counts) / sizeof(sample_counts[0]);
           ++si) {
         const unsigned s = sample_counts[si];
         const bool valid_msaa = (s == 2 || s == 4);

         for (unsigned bi = 0;
              bi < sizeof(sample_sizes) / sizeof(sample_sizes[0]); ++bi) {
            const unsigned b = sample_sizes[bi];
            const bool wide =
               b > AGX_G17P_MAX_UNCOVERED_TILE_BYTES_PER_SAMPLE;

            /* Generic chip_id = 0 (conservative for reload defect). */
            const bool expect_generic =
               agx_chip_agx3_path(chip) && valid_msaa &&
               !(wide && agx_chip_uncovered_tile_ms_reload_defect(chip, 0, s));
            CHECK(hk_msaa_pass_merge_supported(chip, 0, s, b) ==
                  expect_generic);
         }
      }
   }

   /* Concrete HAL200 SoCs: 1-8 B/sample merges at 2x and 4x everywhere. */
   static const uint32_t g17p_ids[] = {
      AGX_CHIP_ID_A18_PRO,
      AGX_CHIP_ID_M4_PRO,
      AGX_CHIP_ID_M4_MAX,
   };
   for (unsigned i = 0; i < sizeof(g17p_ids) / sizeof(g17p_ids[0]); ++i) {
      const uint32_t id = g17p_ids[i];
      CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 2, 0));
      CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 4, 0));
      CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 2, 8));
      CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 4, 8));
      CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 1, 8));
      CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 8, 8));
      /* Wide (> 8 B/sample) respects agx_chip_uncovered_tile_ms_reload_defect:
       * M4 Pro/Max have no 2x reload defect, while 4x and A18 Pro 2x/4x do. */
      CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 2, 16) ==
            (id != AGX_CHIP_ID_A18_PRO));
      CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 4, 16));
   }

   /* G16G (M4) HAL200: 1-8 B/sample merges at 2x/4x; wide merges at 2x, 4x stays off. */
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G16G, 0x8132, 2, 8));
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G16G, 0x8132, 4, 8));
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G16G, 0x8132, 2, 16));
   CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G16G, 0x8132, 4, 16));

   /* M5 (HAL300): merges 2x/4x at any sample size (no uncovered-tile defect). */
   static const enum agx_chip m5_chips[] = {
      AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C,
   };
   for (unsigned i = 0; i < sizeof(m5_chips) / sizeof(m5_chips[0]); ++i) {
      CHECK(hk_msaa_pass_merge_supported(m5_chips[i], 0, 2, 8));
      CHECK(hk_msaa_pass_merge_supported(m5_chips[i], 0, 4, 8));
      CHECK(hk_msaa_pass_merge_supported(m5_chips[i], 0, 2, 16));
      CHECK(hk_msaa_pass_merge_supported(m5_chips[i], 0, 4, 32));
      CHECK(!hk_msaa_pass_merge_supported(m5_chips[i], 0, 8, 8));
   }

   /* G15 (M3) AGX3B: 1-8 B/sample merges at 2x/4x; wide merges at 2x across
    * G15G/G15S/G15C, while 4x wide stays off. */
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G15G, 0, 2, 8));
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G15S, 0, 4, 8));
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G15G, 0, 2, 16));
   CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G15G, 0, 4, 16));
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G15C, 0, 2, 16));
   CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G15C, 0, 4, 16));
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G15S, 0x6030, 2, 16));
   CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G15S, 0x6030, 4, 16));

   /* G18G (M6): merges 2x/4x at any sample size (no uncovered-tile defect). */
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G18G, 0, 2, 8));
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G18G, 0, 4, 8));
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G18G, 0, 2, 16));
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G18G, 0, 4, 32));
   CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G18G, 0, 1, 8));
   CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G18G, 0, 8, 8));

   /* Non-AGX3B/non-M5/non-G18G chips stay off. */
   /* AGX2 (G13/G14): single-sample pass merge enabled; MSAA stays off. */
   CHECK(hk_pass_merge_supported(AGX_CHIP_G13G));
   CHECK(hk_pass_merge_supported(AGX_CHIP_G14G));
   CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G13G, 0, 2, 8));
   CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G14G, 0, 4, 8));

   /* Attachment-subset pass merging policy across all chips. */
   for (unsigned c = 0; c <= AGX_CHIP_UNKNOWN; ++c) {
      const enum agx_chip chip = (enum agx_chip)c;
      CHECK(hk_pass_merge_subset_supported(chip) == hk_pass_merge_supported(chip));
   }

   static const int view_tokens[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
   static const enum agx_chip supported_chips[] = {
      AGX_CHIP_G13G, AGX_CHIP_G14G,
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G16G,
      AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C,
      AGX_CHIP_G18G,
   };
   static const enum agx_chip unsupported_chips[] = {
      AGX_CHIP_G15P, AGX_CHIP_G16P, AGX_CHIP_G17A, AGX_CHIP_UNKNOWN,
   };

   /* Build canonical deferred G-Buffer Pass 1: 5 RTs + D32F + S8. */
   struct hk_pass_merge_pass_desc gbuf = {
      .area = {.offset = {0, 0}, .extent = {1920, 1080}},
      .layer_count = 1,
      .view_mask = 0,
      .flags = 0,
      .color_count = 5,
      .samples = 1,
      .whole_attachments = true,
      .zls_precise = true,
      .width = 1920,
      .height = 1080,
   };
   for (unsigned i = 0; i < 5; ++i) {
      gbuf.color[i] = (struct hk_pass_merge_att_desc){
         .iview = &view_tokens[i],
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .samples = 1,
      };
   }
   gbuf.depth = (struct hk_pass_merge_att_desc){
      .iview = &view_tokens[8],
      .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      .samples = 1,
   };
   gbuf.stencil = (struct hk_pass_merge_att_desc){
      .iview = &view_tokens[9],
      .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      .samples = 1,
   };

   for (unsigned ci = 0; ci < sizeof(supported_chips) / sizeof(supported_chips[0]); ++ci) {
      const enum agx_chip chip = supported_chips[ci];
      struct hk_pass_merge_subset_result res;

      /* Case 1: 5 RTs + Z + S -> 4 RTs + Z (color subset + drop stencil). */
      struct hk_pass_merge_pass_desc p2 = gbuf;
      p2.color_count = 4;
      for (unsigned i = 0; i < 4; ++i)
         p2.color[i].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p2.color[4] = (struct hk_pass_merge_att_desc){0};
      p2.depth.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p2.stencil = (struct hk_pass_merge_att_desc){0};
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p2, &res) == NULL);
      CHECK(res.is_subset);
      CHECK(res.active_color_mask == 0x0f);
      CHECK(res.active_depth && !res.active_stencil);
      CHECK(!res.color_eot_changed && !res.zls_changed && !res.any_resolve);

      /* Case 2: 5 RTs + Z + S -> depth-only (0 RTs + Z, STORE->NONE). */
      struct hk_pass_merge_pass_desc p_zonly = gbuf;
      p_zonly.color_count = 0;
      for (unsigned i = 0; i < 5; ++i)
         p_zonly.color[i] = (struct hk_pass_merge_att_desc){0};
      p_zonly.depth.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p_zonly.depth.store_op = VK_ATTACHMENT_STORE_OP_NONE;
      p_zonly.stencil = (struct hk_pass_merge_att_desc){0};
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_zonly, &res) == NULL);
      CHECK(res.is_subset);
      CHECK(res.active_color_mask == 0x00);
      CHECK(res.active_depth && !res.active_stencil);
      CHECK(!res.color_eot_changed && !res.zls_changed);

      /* Case 3: 5 RTs + Z + S -> depth+stencil-only (0 RTs + Z + S). */
      p_zonly.stencil = gbuf.stencil;
      p_zonly.stencil.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_zonly, &res) == NULL);
      CHECK(res.is_subset && res.active_color_mask == 0x00 &&
            res.active_depth && res.active_stencil);

      /* Case 4: sparse hole subset (colorAttachmentCount=5 with RT1 & RT3 NULL). */
      struct hk_pass_merge_pass_desc p_hole = gbuf;
      for (unsigned i = 0; i < 5; ++i)
         p_hole.color[i].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p_hole.color[1] = (struct hk_pass_merge_att_desc){0};
      p_hole.color[3] = (struct hk_pass_merge_att_desc){0};
      p_hole.depth = (struct hk_pass_merge_att_desc){0};
      p_hole.stencil = (struct hk_pass_merge_att_desc){0};
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_hole, &res) == NULL);
      CHECK(res.is_subset && res.active_color_mask == 0x15 &&
            !res.active_depth && !res.active_stencil);

      /* Case 5: subset with STORE -> DONT_CARE on active RT0 triggers EOT rebuild. */
      struct hk_pass_merge_pass_desc p_drop = p2;
      p_drop.color[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_drop, &res) == NULL);
      CHECK(res.is_subset && res.color_eot_changed && !res.zls_changed);

      /* Case 5b: LOAD_OP_DONT_CARE continuation is allowed when store_op is
       * compatible (and still refuses DONT_CARE -> STORE mismatch). */
      struct hk_pass_merge_pass_desc p_dc = p2;
      p_dc.color[0].load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_dc, &res) == NULL);
      struct hk_pass_merge_pass_desc gbuf_dc_store = gbuf;
      gbuf_dc_store.color[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf_dc_store, &p_dc, &res) != NULL);

      /* Case 6: ordered barrier with ALL resident attachments in attachment-only
       * layouts -> ALLOWED even when descriptor sets are bound! */
      bool lp = false;
      CHECK(hk_pass_merge_ordered_subset_refusal(chip, &gbuf, &p2, true, true,
                                                 false, &lp) == NULL);
      CHECK(lp);

      /* A read-only LOAD cannot prove the previous store was dropped.
       * Refuse descriptor-based proof in both producer load orders.
       */
      const VkImageLayout depth_att =
         VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL;
      const VkImageLayout stencil_att =
         VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL;
      CHECK(hk_pass_merge_depth_excludes_descriptors(depth_att));
      CHECK(!hk_pass_merge_stencil_excludes_descriptors(depth_att));
      CHECK(hk_pass_merge_stencil_excludes_descriptors(stencil_att));
      CHECK(!hk_pass_merge_depth_excludes_descriptors(stencil_att));
      CHECK(!hk_pass_merge_stencil_excludes_descriptors(
         VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL));

      struct hk_pass_merge_pass_desc producer = gbuf, next = p2;
      producer.depth.layout = next.depth.layout =
         VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;
      const VkAttachmentLoadOp loads[] = {VK_ATTACHMENT_LOAD_OP_LOAD,
                                          VK_ATTACHMENT_LOAD_OP_CLEAR,
                                          VK_ATTACHMENT_LOAD_OP_DONT_CARE};
      for (unsigned i = 0; i < 3; ++i) {
         producer.depth.load_op = loads[i];
         for (unsigned j = 0; j < 3; ++j) {
            next.depth.load_op = loads[j];
            lp = true;
            CHECK(hk_pass_merge_ordered_subset_refusal(
                     chip, &producer, &next, true, true, false, &lp) != NULL);
            CHECK(!lp);
            lp = true;
            CHECK(hk_pass_merge_ordered_subset_refusal(
                     chip, &producer, &next, true, false, true, &lp) != NULL);
            CHECK(!lp);
         }
      }

      next = p2;
      producer = gbuf;
      producer.depth.layout = next.depth.layout = depth_att;
      producer.stencil = (struct hk_pass_merge_att_desc){0};
      lp = false;
      CHECK(hk_pass_merge_ordered_subset_refusal(
               chip, &producer, &next, true, true, true, &lp) == NULL);
      CHECK(lp);

      /* Negative 1: ordered barrier where an INACTIVE resident RT (RT4) is in
       * GENERAL layout + descriptor set bound -> MUST REFUSE when att_available,
       * ALLOWED when !att_available! */
      struct hk_pass_merge_pass_desc gbuf_gen = gbuf;
      gbuf_gen.color[4].layout = VK_IMAGE_LAYOUT_GENERAL;
      lp = true;
      CHECK(hk_pass_merge_ordered_subset_refusal(chip, &gbuf_gen, &p2, true,
                                                 true, false, &lp) != NULL);
      CHECK(!lp);
      CHECK(hk_pass_merge_ordered_subset_refusal(chip, &gbuf_gen, &p2, false,
                                                 true, false, &lp) == NULL);

      /* Negative 2: ordered barrier where an INACTIVE resident stencil is
       * aliasable -> MUST REFUSE when att_available, ALLOWED when !att_available! */
      struct hk_pass_merge_pass_desc gbuf_alias = gbuf;
      gbuf_alias.stencil.aliasable = true;
      CHECK(hk_pass_merge_ordered_subset_refusal(chip, &gbuf_alias, &p2, true,
                                                 false, false, &lp) != NULL);
      CHECK(hk_pass_merge_ordered_subset_refusal(chip, &gbuf_alias, &p2, false,
                                                 false, false, &lp) == NULL);

      /* Negative 3: ordered barrier where an INACTIVE resident RT has feedback
       * loop flag -> MUST REFUSE unconditionally (even when !att_available)! */
      struct hk_pass_merge_pass_desc gbuf_fb = gbuf;
      gbuf_fb.color[4].flags =
         VK_RENDERING_ATTACHMENT_INPUT_ATTACHMENT_FEEDBACK_BIT_KHR;
      CHECK(hk_pass_merge_ordered_subset_refusal(chip, &gbuf_fb, &p2, true,
                                                 false, false, &lp) != NULL);
      CHECK(hk_pass_merge_ordered_subset_refusal(chip, &gbuf_fb, &p2, false,
                                                 false, false, &lp) != NULL);

      /* Negative 4: adding a new attachment not resident in Pass 1 -> MUST REFUSE! */
      struct hk_pass_merge_pass_desc p_add = gbuf;
      p_add.color_count = 6;
      for (unsigned i = 0; i < 6; ++i) {
         p_add.color[i] = gbuf.color[0];
         p_add.color[i].iview = &view_tokens[i];
         p_add.color[i].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      }
      p_add.depth.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p_add.stencil.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_add, &res) != NULL);

      /* Negative 5: adding depth when Pass 1 had no depth -> MUST REFUSE! */
      struct hk_pass_merge_pass_desc gbuf_noz = gbuf;
      gbuf_noz.depth = (struct hk_pass_merge_att_desc){0};
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf_noz, &p2, &res) != NULL);

      /* Negative 6: attachmentless Pass 2 (0 RTs, no Z, no S) -> MUST REFUSE! */
      struct hk_pass_merge_pass_desc p_empty = gbuf;
      p_empty.color_count = 0;
      for (unsigned i = 0; i < 5; ++i)
         p_empty.color[i] = (struct hk_pass_merge_att_desc){0};
      p_empty.depth = (struct hk_pass_merge_att_desc){0};
      p_empty.stencil = (struct hk_pass_merge_att_desc){0};
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_empty, &res) != NULL);

      /* Negative 7: LOAD_OP_CLEAR on active subset attachment -> MUST REFUSE! */
      struct hk_pass_merge_pass_desc p_clr = p2;
      p_clr.color[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_clr, &res) != NULL);

      /* Negative 8: view mismatch on active subset attachment -> MUST REFUSE! */
      struct hk_pass_merge_pass_desc p_view = p2;
      p_view.color[2].iview = &view_tokens[7];
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_view, &res) != NULL);

      /* Negative 9: incompatible store op (DONT_CARE -> STORE) -> MUST REFUSE! */
      struct hk_pass_merge_pass_desc gbuf_dc = gbuf;
      gbuf_dc.color[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf_dc, &p2, &res) != NULL);
   }

   /* Unsupported chips MUST refuse subset merges. */
   for (unsigned ci = 0; ci < sizeof(unsupported_chips) / sizeof(unsupported_chips[0]); ++ci) {
      struct hk_pass_merge_pass_desc p2 = gbuf;
      p2.color_count = 4;
      for (unsigned i = 0; i < 4; ++i)
         p2.color[i].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p2.color[4] = (struct hk_pass_merge_att_desc){0};
      p2.depth.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p2.stencil = (struct hk_pass_merge_att_desc){0};
      struct hk_pass_merge_subset_result res;
      CHECK(hk_pass_merge_eval_subset(unsupported_chips[ci], &gbuf, &p2, &res) != NULL);
   }

   /* Epilog colour remap helper checks (including alpha-to-coverage on RT0). */
   CHECK(hk_pass_merge_effective_color_remap(2, true, false, 2) == 2);
   CHECK(hk_pass_merge_effective_color_remap(-1, true, false, 2) == -1);
   CHECK(hk_pass_merge_effective_color_remap(2, false, false, 2) == -1);
   CHECK(hk_pass_merge_effective_color_remap(0, false, false, 0) == -1);
   CHECK(hk_pass_merge_effective_color_remap(0, false, true, 0) == 0);
   CHECK(hk_pass_merge_effective_color_remap(1, false, true, 1) == -1);

   /* Attachment-local att_available narrowing and Vulkan execution-chain
    * promotion invariant (HK_PASS_MERGE_LOCAL_ATT). */
   {
      CHECK(hk_pass_merge_barrier_is_att_local_only(
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         false, false));
      CHECK(hk_pass_merge_barrier_is_att_local_only(
         VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
         false, false));
      /* Buffer, transition, empty dstStage, non-local stage, or non-local
       * access MUST NOT classify as attachment-local-only. */
      CHECK(!hk_pass_merge_barrier_is_att_local_only(
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT, true, false));
      CHECK(!hk_pass_merge_barrier_is_att_local_only(
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT, false, true));
      CHECK(!hk_pass_merge_barrier_is_att_local_only(
         VK_PIPELINE_STAGE_2_NONE, 0, false, false));
      CHECK(!hk_pass_merge_barrier_is_att_local_only(
         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0, false, false));
      CHECK(!hk_pass_merge_barrier_is_att_local_only(
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_ACCESS_2_SHADER_READ_BIT, false, false));

      /* 1. COLOR_OUT[COL_W] -> COLOR_OUT[COL_R|COL_W] on an ALIAS_BIT RT
       * records att_local_avail_stages without setting att_available, so
       * aliasable RT merges cleanly; chaining COLOR_OUT[0] -> FS[SHADER_READ]
       * promotes att_available=true and refuses aliasable RT. */
      bool att_avail = false;
      VkPipelineStageFlags2 local_stages = 0;
      hk_pass_merge_note_att_avail(
         &att_avail, &local_stages,
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         false, false, false, false, true, true);
      CHECK(!att_avail);
      CHECK(local_stages != 0);

      struct hk_pass_merge_pass_desc p_alias = gbuf;
      struct hk_pass_merge_pass_desc p2_alias = gbuf;
      p_alias.color[0].aliasable = true;
      p2_alias.color[0].aliasable = true;
      for (unsigned i = 0; i < 5; ++i)
         p2_alias.color[i].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p2_alias.depth.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p2_alias.stencil.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      bool lp = false;
      CHECK(hk_pass_merge_ordered_subset_refusal(
               AGX_CHIP_G17P, &p_alias, &p2_alias, att_avail, true, false,
               &lp) == NULL);

      /* Earlier stage VERTEX_SHADER does NOT chain from COLOR_OUT. */
      hk_pass_merge_note_att_avail(
         &att_avail, &local_stages, VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, 0,
         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT,
         false, false, false, false, true, true);
      CHECK(!att_avail);

      /* Unrelated local image barrier from ALL_GRAPHICS -> FRAGMENT_SHADER
       * extends execution chain without promoting att_available. */
      hk_pass_merge_note_att_avail(
         &att_avail, &local_stages, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, false, false, true, false, true,
         true);
      CHECK(!att_avail);
      CHECK((local_stages & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) != 0);

      /* Subsequent global FRAGMENT_SHADER[0] -> FRAGMENT_SHADER[SHADER_READ]
       * chains through the extended stages and MUST promote att_available! */
      hk_pass_merge_note_att_avail(
         &att_avail, &local_stages, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0,
         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT,
         false, false, false, false, true, true);
      CHECK(att_avail);
      CHECK(hk_pass_merge_ordered_subset_refusal(
               AGX_CHIP_G17P, &p_alias, &p2_alias, att_avail, true, false,
               &lp) != NULL);

      /* 2. Direct chaining from COLOR_OUT / ALL_GRAPHICS / ALL_COMMANDS /
       * BOTTOM_OF_PIPE all promote att_available immediately. */
      static const VkPipelineStageFlags2 chain_srcs[] = {
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
      };
      for (unsigned i = 0; i < sizeof(chain_srcs) / sizeof(chain_srcs[0]); ++i) {
         att_avail = false;
         local_stages = 0;
         hk_pass_merge_note_att_avail(
            &att_avail, &local_stages,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
               VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            false, false, false, false, true, true);
         CHECK(!att_avail);
         hk_pass_merge_note_att_avail(
            &att_avail, &local_stages, chain_srcs[i], 0,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_READ_BIT, false, false, false, false, true,
            true);
         CHECK(att_avail);
      }

      /* 3. EARLY_Z logically precedes FRAGMENT_SHADER: EARLY_Z[DS_W] ->
       * EARLY_Z[DS_R] followed by FRAGMENT_SHADER[0] -> FS[SHADER_READ] MUST
       * promote att_available! */
      att_avail = false;
      local_stages = 0;
      hk_pass_merge_note_att_avail(
         &att_avail, &local_stages,
         VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
         VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT, false, false, false,
         false, true, true);
      CHECK(!att_avail);
      hk_pass_merge_note_att_avail(
         &att_avail, &local_stages, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0,
         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT,
         false, false, false, false, true, true);
      CHECK(att_avail);

      /* 4. Escape hatch local_att_enabled=false sets att_available immediately. */
      att_avail = false;
      local_stages = 0;
      hk_pass_merge_note_att_avail(
         &att_avail, &local_stages,
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         false, false, false, false, true, false);
      CHECK(att_avail);
      CHECK(local_stages == 0);

      /* 5. ACCELERATION_STRUCTURE_COPY_BIT_KHR is part of ALL_TRANSFER_BIT. */
      CHECK((hk_pass_merge_stage_after_mask(
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT) &
             VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR) != 0);
      CHECK((hk_pass_merge_stage_after_mask(
                VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR) &
             VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT) != 0);

      /* 6. hk_pass_merge_chain multi-hop replay, append, and fail-closed
       * overflow semantics (zero incoming stages stay zero/unpromoted). */
      struct hk_pass_merge_chain c1 = {0}, c2 = {0};
      hk_pass_merge_chain_add(
         &c1, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT, false);
      hk_pass_merge_chain_add(
         &c2, VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, true);
      hk_pass_merge_chain_append(&c1, &c2);

      att_avail = false;
      local_stages = 0;
      hk_pass_merge_chain_replay(&c1, &att_avail, &local_stages);
      CHECK(!att_avail && local_stages == 0);

      local_stages =
         hk_pass_merge_stage_after_mask(VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
      hk_pass_merge_chain_replay(&c1, &att_avail, &local_stages);
      CHECK(att_avail);
      CHECK((local_stages & VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT) != 0);

      /* Overflow without a promoting barrier widens stages to UINT64_MAX on
       * non-zero input without promoting; adding a promoting barrier after
       * overflow promotes on any non-zero input (never on zero input). */
      struct hk_pass_merge_chain cov = {0};
      const VkPipelineStageFlags2 distinct_dsts[HK_PASS_MERGE_CHAIN_MAX + 2] = {
         VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
         VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         VK_PIPELINE_STAGE_2_COPY_BIT,
         VK_PIPELINE_STAGE_2_BLIT_BIT,
         VK_PIPELINE_STAGE_2_CLEAR_BIT,
         VK_PIPELINE_STAGE_2_RESOLVE_BIT,
         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
      };
      for (unsigned i = 0; i < HK_PASS_MERGE_CHAIN_MAX + 1; ++i) {
         hk_pass_merge_chain_add(&cov, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                 distinct_dsts[i], false);
      }
      CHECK(cov.overflow && !cov.overflow_promotes);

      att_avail = false;
      local_stages = 0;
      hk_pass_merge_chain_replay(&cov, &att_avail, &local_stages);
      CHECK(!att_avail && local_stages == 0);

      local_stages = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
      hk_pass_merge_chain_replay(&cov, &att_avail, &local_stages);
      CHECK(!att_avail && local_stages == ~(VkPipelineStageFlags2)0);

      hk_pass_merge_chain_add(&cov, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, true);
      CHECK(cov.overflow_promotes);
      att_avail = false;
      local_stages = 0;
      hk_pass_merge_chain_replay(&cov, &att_avail, &local_stages);
      CHECK(!att_avail);
      local_stages = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
      hk_pass_merge_chain_replay(&cov, &att_avail, &local_stages);
      CHECK(att_avail);
   }

   /* Depth/stencil-only Pass 1 -> colour-adding Pass 2 policy. */
   {
      struct hk_pass_merge_pass_desc prev = {
         .samples = 1,
         .layer_count = 1,
         .width = 1920,
         .height = 1080,
         .whole_attachments = true,
         .depth = {
            .iview = (void *)0x1000,
            .samples = 1,
            .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
            .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         },
         .stencil = {
            .iview = (void *)0x1000,
            .samples = 1,
            .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
            .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         },
      };
      struct hk_pass_merge_pass_desc next = prev;
      next.depth.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      next.stencil.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      next.color_count = 1;
      next.color[0] = (struct hk_pass_merge_att_desc){
         .iview = (void *)0x2000,
         .samples = 1,
         .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      };

      struct hk_pass_merge_subset_result res = {0};
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &prev, &next, &res) == NULL);
      CHECK(res.color_added);
      CHECK(res.color_eot_changed);
      CHECK(res.active_color_mask == 1);
      CHECK(res.active_depth && res.active_stencil);

      /* DONT_CARE with STORE is accepted, but DONT_CARE + STORE_OP_NONE
       * (background-load no_store_wa) and LOAD_OP_NONE are refused. */
      next.color[0].load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &prev, &next, &res) == NULL);
      CHECK(res.color_added && res.active_color_mask == 1);

      next.color[0].store_op = VK_ATTACHMENT_STORE_OP_NONE;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &prev, &next, &res) != NULL);
      next.color[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;

      next.color[0].load_op = VK_ATTACHMENT_LOAD_OP_NONE;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &prev, &next, &res) != NULL);

      /* LOAD_OP_LOAD on a newly added colour target is refused. */
      next.color[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &prev, &next, &res) != NULL);
      next.color[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;

      /* Ordered continuation with colour-add in GENERAL layout must drop
       * layout_proof even when Pass 1 depth/stencil was attachment-only,
       * so bound descriptor sets/buffers are refused. */
      {
         struct hk_pass_merge_pass_desc gen_next = next;
         gen_next.color[0].layout = VK_IMAGE_LAYOUT_GENERAL;
         bool lp = true;
         CHECK(hk_pass_merge_ordered_subset_refusal(
                  AGX_CHIP_G17P, &prev, &gen_next, true, true, false, &lp) !=
               NULL);
         CHECK(!lp);
         CHECK(hk_pass_merge_ordered_subset_refusal(
                  AGX_CHIP_G17P, &prev, &gen_next, true, false, true, &lp) !=
               NULL);
         CHECK(!lp);
         CHECK(hk_pass_merge_ordered_subset_refusal(
                  AGX_CHIP_G17P, &prev, &gen_next, true, false, false, &lp) ==
               NULL);
         CHECK(!lp);

         /* Attachment-only added colour keeps layout_proof. */
         CHECK(hk_pass_merge_ordered_subset_refusal(
                  AGX_CHIP_G17P, &prev, &next, true, true, false, &lp) == NULL);
         CHECK(lp);

         /* Aliasable added colour is refused when att_available. */
         gen_next.color[0].aliasable = true;
         CHECK(hk_pass_merge_ordered_subset_refusal(
                  AGX_CHIP_G17P, &prev, &gen_next, true, false, false, &lp) !=
               NULL);
      }

      /* Depth-only OPAQUE/PUNCH_THROUGH draws with tag writes enabled can
       * hide the tile BG shader: AGX3 uses an ordered translucent boundary
       * clear draw when conditional rendering is inactive; non-AGX3 or active
       * conditional rendering refuses LOAD_OP_CLEAR colour-add; DONT_CARE and
       * streams without HSR BG-skip draws need no boundary clear. */
      {
         bool need_clear = false;
         CHECK(hk_pass_merge_color_add_boundary_clear(
                  AGX_CHIP_G15G, true, 0x1, false, &need_clear) == NULL);
         CHECK(need_clear);
         CHECK(hk_pass_merge_color_add_boundary_clear(
                  AGX_CHIP_G16G, true, 0x1, false, &need_clear) == NULL);
         CHECK(need_clear);
         CHECK(hk_pass_merge_color_add_boundary_clear(
                  AGX_CHIP_G17P, true, 0x1, false, &need_clear) == NULL);
         CHECK(need_clear);
         CHECK(hk_pass_merge_color_add_boundary_clear(
                  AGX_CHIP_G17G, true, 0x1, false, &need_clear) == NULL);
         CHECK(need_clear);
         CHECK(hk_pass_merge_color_add_boundary_clear(
                  AGX_CHIP_G18G, true, 0x1, false, &need_clear) == NULL);
         CHECK(need_clear);

         /* Conditional rendering or AGX2 classic PPP (G13/G14) refuses. */
         CHECK(hk_pass_merge_color_add_boundary_clear(
                  AGX_CHIP_G17P, true, 0x1, true, &need_clear) != NULL);
         CHECK(!need_clear);
         CHECK(hk_pass_merge_color_add_boundary_clear(
                  AGX_CHIP_G14G, true, 0x1, false, &need_clear) != NULL);
         CHECK(!need_clear);
         CHECK(hk_pass_merge_color_add_boundary_clear(
                  AGX_CHIP_G13G, true, 0x1, false, &need_clear) != NULL);
         CHECK(!need_clear);

         /* No BG-skip draws or DONT_CARE (clear mask 0) needs no boundary clear. */
         CHECK(hk_pass_merge_color_add_boundary_clear(
                  AGX_CHIP_G13G, false, 0x1, false, &need_clear) == NULL);
         CHECK(!need_clear);
         CHECK(hk_pass_merge_color_add_boundary_clear(
                  AGX_CHIP_G13G, true, 0x0, true, &need_clear) == NULL);
         CHECK(!need_clear);
      }

      /* AGX3C, AGX3D, and AGX2 accept colour-adding policy; unknown chips refuse. */
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17G, &prev, &next, &res) ==
            NULL);
      CHECK(res.color_added && res.active_color_mask == 1);
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G18G, &prev, &next, &res) ==
            NULL);
      CHECK(res.color_added && res.active_color_mask == 1);
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G13G, &prev, &next, &res) ==
            NULL);
      CHECK(res.color_added && res.active_color_mask == 1);
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_UNKNOWN, &prev, &next, &res) !=
            NULL);

      /* MSAA, layered, partial area, resolve, flags, feedback loop refused. */
      struct hk_pass_merge_pass_desc bad_p = prev, bad_n = next;
      bad_p.samples = 4;
      bad_p.depth.samples = 4;
      bad_p.stencil.samples = 4;
      bad_n.samples = 4;
      bad_n.depth.samples = 4;
      bad_n.stencil.samples = 4;
      bad_n.color[0].samples = 4;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &bad_p, &bad_n, &res) != NULL);

      bad_p = prev;
      bad_n = next;
      bad_p.whole_attachments = false;
      bad_n.whole_attachments = false;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &bad_p, &bad_n, &res) != NULL);

      bad_p = prev;
      bad_n = next;
      bad_n.color[0].resolve_mode = VK_RESOLVE_MODE_AVERAGE_BIT;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &bad_p, &bad_n, &res) != NULL);

      bad_p = prev;
      bad_n = next;
      bad_n.color[0].feedback_loop = true;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &bad_p, &bad_n, &res) != NULL);
   }

   /* Speculative unwritten-colour continuation (deferred_color_mask):
    * Pass 2 shares depth/stencil with Pass 1 (no shared active colour slots)
    * and binds mismatched or extra LOAD/NONE + STORE/NONE colour attachments. */
   {
      const struct hk_pass_merge_att_desc c0_prev = {
         .iview = (const void *)0x100,
         .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .samples = 1,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      };
      const struct hk_pass_merge_att_desc c0_next = {
         .iview = (const void *)0x300,
         .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .samples = 1,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      };
      const struct hk_pass_merge_att_desc ds_prev = {
         .iview = (const void *)0x200,
         .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .samples = 1,
         .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      };
      const struct hk_pass_merge_att_desc ds_next = {
         .iview = (const void *)0x200,
         .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .samples = 1,
         .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      };
      struct hk_pass_merge_pass_desc prev = {
         .area = {{0, 0}, {128, 128}},
         .width = 128,
         .height = 128,
         .layer_count = 1,
         .samples = 1,
         .whole_attachments = true,
         .zls_precise = true,
         .color_count = 1,
         .color = {c0_prev},
         .depth = ds_prev,
         .stencil = ds_prev,
      };
      struct hk_pass_merge_pass_desc next = prev;
      next.color[0] = c0_next;
      next.depth = ds_next;
      next.stencil = ds_next;

      struct hk_pass_merge_subset_result res;

      /* Positive: LOAD/NONE x STORE/NONE on mismatched view, plus extra slot. */
      const VkAttachmentLoadOp ok_loads[] = {
         VK_ATTACHMENT_LOAD_OP_LOAD,
         VK_ATTACHMENT_LOAD_OP_NONE,
      };
      const VkAttachmentStoreOp ok_stores[] = {
         VK_ATTACHMENT_STORE_OP_STORE,
         VK_ATTACHMENT_STORE_OP_NONE,
      };
      for (unsigned li = 0; li < sizeof(ok_loads) / sizeof(ok_loads[0]); ++li) {
         for (unsigned si = 0; si < sizeof(ok_stores) / sizeof(ok_stores[0]); ++si) {
            struct hk_pass_merge_pass_desc n = next;
            n.color[0].load_op = ok_loads[li];
            n.color[0].store_op = ok_stores[si];
            CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &prev, &n, &res) ==
                  NULL);
            CHECK(res.deferred_color_mask == 0x1);
            CHECK(res.active_color_mask == 0x0);
            CHECK(res.active_depth && res.active_stencil && res.is_subset);
            CHECK(!res.color_added && !res.color_eot_changed &&
                  !res.zls_changed);
         }
      }

      /* Extra slot beyond prev.color_count also defers cleanly. */
      {
         struct hk_pass_merge_pass_desc n = next;
         n.color_count = 2;
         n.color[1] = c0_next;
         n.color[1].iview = (const void *)0x301;
         CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &prev, &n, &res) ==
               NULL);
         CHECK(res.deferred_color_mask == 0x3);
         CHECK(res.active_color_mask == 0x0);
      }

      /* Works across supported AGX chips; refused on unknown. */
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G16G, &prev, &next, &res) ==
            NULL);
      CHECK(res.deferred_color_mask == 0x1);
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17G, &prev, &next, &res) ==
            NULL);
      CHECK(res.deferred_color_mask == 0x1);
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G18G, &prev, &next, &res) ==
            NULL);
      CHECK(res.deferred_color_mask == 0x1);
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G13G, &prev, &next, &res) ==
            NULL);
      CHECK(res.deferred_color_mask == 0x1);
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_UNKNOWN, &prev, &next, &res) !=
            NULL);

      /* Negative: CLEAR / DONT_CARE loadOp, DONT_CARE storeOp, resolve, flags,
       * feedback loop, aliasable, sample mismatch. */
      struct hk_pass_merge_pass_desc bad_p, bad_n;
      bad_n = next;
      bad_n.color[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &prev, &bad_n, &res) !=
            NULL);

      bad_n = next;
      bad_n.color[0].load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &prev, &bad_n, &res) !=
            NULL);

      bad_n = next;
      bad_n.color[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &prev, &bad_n, &res) !=
            NULL);

      bad_n = next;
      bad_n.color[0].resolve_mode = VK_RESOLVE_MODE_AVERAGE_BIT;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &prev, &bad_n, &res) !=
            NULL);

      bad_n = next;
      bad_n.color[0].flags = 1;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &prev, &bad_n, &res) !=
            NULL);

      bad_n = next;
      bad_n.color[0].feedback_loop = true;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &prev, &bad_n, &res) !=
            NULL);

      bad_n = next;
      bad_n.color[0].layout =
         VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &prev, &bad_n, &res) !=
            NULL);

      bad_n = next;
      bad_n.color[0].aliasable = true;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &prev, &bad_n, &res) !=
            NULL);

      bad_n = next;
      bad_n.color[0].samples = 4;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &prev, &bad_n, &res) !=
            NULL);

      /* Negative: mixed shared active colour + deferred colour refused. */
      bad_p = prev;
      bad_p.color_count = 2;
      bad_p.color[1] = c0_prev;
      bad_p.color[1].iview = (const void *)0x101;
      bad_n = bad_p;
      bad_n.color[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      bad_n.color[1] = c0_next;
      bad_n.color[1].iview = (const void *)0x301;
      bad_n.depth = ds_next;
      bad_n.stencil = ds_next;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &bad_p, &bad_n, &res) !=
            NULL);

      /* Negative: prev depth/stencil not stored (materialization needs ZLS). */
      bad_p = prev;
      bad_n = next;
      bad_p.depth.store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      bad_n.depth.store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &bad_p, &bad_n, &res) !=
            NULL);

      bad_p = prev;
      bad_n = next;
      bad_p.stencil.store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      bad_n.stencil.store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &bad_p, &bad_n, &res) !=
            NULL);

      /* Secondary CBs support speculative deferred-color continuation too. */
      struct hk_pass_merge_pass_desc sec_p = prev;
      struct hk_pass_merge_pass_desc sec_n = next;
      sec_p.flags |= VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
      sec_n.flags |= VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &prev, &sec_n, &res) ==
            NULL);
      CHECK(res.deferred_color_mask == 0x1 && res.active_color_mask == 0);
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &sec_p, &sec_n, &res) ==
            NULL);
      CHECK(res.deferred_color_mask == 0x1 && res.active_color_mask == 0);

      /* Negative: zls_changed, or no active depth/stencil. */
      bad_n = next;
      bad_n.depth.store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &prev, &bad_n, &res) !=
            NULL);

      bad_n = next;
      bad_n.depth = (struct hk_pass_merge_att_desc){0};
      bad_n.stencil = (struct hk_pass_merge_att_desc){0};
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &prev, &bad_n, &res) !=
            NULL);
   }

   /* Attachment pNext no-op classifier (vk_common_CmdBeginRenderPass always
    * chains VkRenderingAttachmentFlagsInfoKHR with flags == 0). */
   {
      CHECK(hk_pass_merge_att_pnext_is_noop(NULL));

      VkRenderingAttachmentFlagsInfoKHR flags_zero = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR,
         .flags = 0,
      };
      CHECK(hk_pass_merge_att_pnext_is_noop(&flags_zero));

      VkRenderingAttachmentFlagsInfoKHR flags_nonzero = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR,
         .flags = VK_ATTACHMENT_DESCRIPTION_MAY_ALIAS_BIT,
      };
      CHECK(!hk_pass_merge_att_pnext_is_noop(&flags_nonzero));

      VkAttachmentFeedbackLoopInfoEXT fb_false = {
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_FEEDBACK_LOOP_INFO_EXT,
         .feedbackLoopEnable = VK_FALSE,
      };
      CHECK(hk_pass_merge_att_pnext_is_noop(&fb_false));

      VkAttachmentFeedbackLoopInfoEXT fb_true = {
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_FEEDBACK_LOOP_INFO_EXT,
         .feedbackLoopEnable = VK_TRUE,
      };
      CHECK(!hk_pass_merge_att_pnext_is_noop(&fb_true));

      /* Chained no-op structs pass; chaining a non-noop or unknown fails. */
      flags_zero.pNext = &fb_false;
      CHECK(hk_pass_merge_att_pnext_is_noop(&flags_zero));

      flags_zero.pNext = &fb_true;
      CHECK(!hk_pass_merge_att_pnext_is_noop(&flags_zero));

      VkBaseInStructure unknown = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      };
      flags_zero.pNext = &unknown;
      CHECK(!hk_pass_merge_att_pnext_is_noop(&flags_zero));
      CHECK(!hk_pass_merge_att_pnext_is_noop(&unknown));
   }

   /* A barrier between passes that moved a resident attachment to a
    * descriptor-readable layout sets prev.descriptor_reachable, which drops
    * layout_proof and refuses bound descriptor sets/buffers while still
    * allowing a merge when no descriptor is bound. */
   {
      struct hk_pass_merge_pass_desc prev = {
         .area = {{0, 0}, {64, 64}},
         .layer_count = 1,
         .color_count = 2,
         .samples = 1,
         .whole_attachments = true,
         .width = 64,
         .height = 64,
      };
      prev.color[0] = (struct hk_pass_merge_att_desc){
         .iview = (void *)0x1,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      };
      prev.color[1] = (struct hk_pass_merge_att_desc){
         .iview = (void *)0x2,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      };
      struct hk_pass_merge_pass_desc next = prev;
      next.color_count = 1;
      next.color[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      next.color[1] = (struct hk_pass_merge_att_desc){0};

      bool lp = false;
      CHECK(hk_pass_merge_resident_excludes_descriptors(AGX_CHIP_G18G, &prev));
      CHECK(hk_pass_merge_ordered_subset_refusal(
               AGX_CHIP_G18G, &prev, &next, true, true, false, &lp) == NULL);
      CHECK(lp);

      prev.descriptor_reachable = true;
      CHECK(!hk_pass_merge_resident_excludes_descriptors(AGX_CHIP_G18G, &prev));
      CHECK(hk_pass_merge_ordered_subset_refusal(
               AGX_CHIP_G18G, &prev, &next, true, true, false, &lp) != NULL);
      CHECK(!lp);
      CHECK(hk_pass_merge_ordered_subset_refusal(
               AGX_CHIP_G18G, &prev, &next, true, false, true, &lp) != NULL);
      CHECK(!lp);
      CHECK(hk_pass_merge_ordered_subset_refusal(
               AGX_CHIP_G18G, &prev, &next, true, false, false, &lp) == NULL);
      CHECK(!lp);
   }

   /* Part A: remapped superset -> subset (e.g. 8RT + Z + S -> 2RT {rt0, rt2}
    * + Z + S) and return to 8RT + Z + S. */
   {
      struct hk_pass_merge_pass_desc prev = {
         .area = {{0, 0}, {128, 128}},
         .layer_count = 1,
         .color_count = 8,
         .samples = 1,
         .whole_attachments = true,
         .width = 128,
         .height = 128,
      };
      for (uint32_t i = 0; i < 8; ++i) {
         prev.color[i] = (struct hk_pass_merge_att_desc){
            .iview = (const void *)(uintptr_t)(0x100 + i),
            .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
            .samples = 1,
         };
      }
      prev.depth = (struct hk_pass_merge_att_desc){
         .iview = (const void *)0x200,
         .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .samples = 1,
      };
      prev.stencil = prev.depth;

      struct hk_pass_merge_pass_desc next = prev;
      next.color_count = 2;
      memset(next.color, 0, sizeof(next.color));
      next.color[0] = prev.color[0];
      next.color[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      next.color[1] = prev.color[2];
      next.color[1].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      next.depth.store_op = VK_ATTACHMENT_STORE_OP_NONE;
      next.stencil = (struct hk_pass_merge_att_desc){0};

      struct hk_pass_merge_subset_result res;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &prev, &next, &res) ==
            NULL);
      CHECK(res.color_remapped);
      CHECK(!res.color_upgraded);
      CHECK(res.is_subset);
      CHECK(res.active_color_mask == ((1u << 0) | (1u << 2)));
      CHECK(res.color_tile_to_api[0] == 0);
      CHECK(res.color_tile_to_api[2] == 1);
      CHECK(res.color_tile_to_api[1] == -1);
      CHECK(res.active_depth && !res.active_stencil);

      /* Ordered check over remapped subset checks prev[2] against next[1]. */
      bool lp = false;
      CHECK(hk_pass_merge_ordered_subset_refusal_ex(
               AGX_CHIP_G17P, &prev, &next, &res, true, true, false, &lp) ==
            NULL);
      CHECK(lp);
      next.color[1].layout = VK_IMAGE_LAYOUT_GENERAL;
      CHECK(hk_pass_merge_ordered_subset_refusal_ex(
               AGX_CHIP_G17P, &prev, &next, &res, true, true, false, &lp) !=
            NULL);
      next.color[1].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

      /* Negative: duplicate target view in remapped subset refused. */
      struct hk_pass_merge_pass_desc bad = next;
      bad.color[1].iview = prev.color[0].iview;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &prev, &bad, &res) !=
            NULL);

      /* Negative: unknown view not in prev refuses remapped subset (and
       * upgrade when prev already has views absent from next). */
      bad = next;
      bad.color[1].iview = (const void *)0x999;
      CHECK(hk_pass_merge_eval_subset(AGX_CHIP_G17P, &prev, &bad, &res) !=
            NULL);
   }

   /* Part B: remapped subset -> superset with optional Z/S add
    * (2RT {rt0, rt2} + z:L- -> 8RT + z:L- + s:L-). */
   {
      struct hk_pass_merge_pass_desc prev = {
         .area = {{0, 0}, {128, 128}},
         .layer_count = 1,
         .color_count = 2,
         .samples = 1,
         .whole_attachments = true,
         .width = 128,
         .height = 128,
      };
      prev.color[0] = (struct hk_pass_merge_att_desc){
         .iview = (const void *)0x300,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .samples = 1,
      };
      prev.color[1] = (struct hk_pass_merge_att_desc){
         .iview = (const void *)0x302,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .samples = 1,
      };
      prev.depth = (struct hk_pass_merge_att_desc){
         .iview = (const void *)0x400,
         .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
         .store_op = VK_ATTACHMENT_STORE_OP_NONE,
         .samples = 1,
      };

      struct hk_pass_merge_pass_desc next = prev;
      next.color_count = 8;
      for (uint32_t i = 0; i < 8; ++i) {
         next.color[i] = (struct hk_pass_merge_att_desc){
            .iview = (const void *)(uintptr_t)(0x300 + i),
            .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
            .samples = 1,
         };
      }
      next.stencil = (struct hk_pass_merge_att_desc){
         .iview = (const void *)0x400,
         .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
         .store_op = VK_ATTACHMENT_STORE_OP_NONE,
         .samples = 1,
      };

      struct hk_pass_merge_subset_result res;
      CHECK(hk_pass_merge_eval_subset_ex(AGX_CHIP_G17P, &prev, &next, true,
                                         &res) == NULL);
      CHECK(res.color_upgraded);
      CHECK(!res.color_remapped);
      CHECK(res.stencil_added);
      CHECK(!res.depth_added);
      CHECK(res.prev_to_next_color[0] == 0);
      CHECK(res.prev_to_next_color[1] == 2);
      CHECK(res.added_color_mask == (uint8_t)(0xffu & ~((1u << 0) | (1u << 2))));
      CHECK(res.active_color_mask == 0xffu);
      CHECK(res.active_depth && res.active_stencil);

      /* Ordered check over upgraded pass verifies added color & stencil slots. */
      bool lp = false;
      CHECK(hk_pass_merge_ordered_subset_refusal_ex(
               AGX_CHIP_G17P, &prev, &next, &res, true, true, false, &lp) ==
            NULL);
      CHECK(lp);
      next.color[5].layout = VK_IMAGE_LAYOUT_GENERAL;
      CHECK(hk_pass_merge_ordered_subset_refusal_ex(
               AGX_CHIP_G17P, &prev, &next, &res, true, true, false, &lp) !=
            NULL);
      CHECK(!lp);
      next.color[5].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

      /* allow_upgrade=false refuses superset upgrade cleanly. */
      CHECK(hk_pass_merge_eval_subset_ex(AGX_CHIP_G17P, &prev, &next, false,
                                         &res) != NULL);

      /* Pure permutation ({rt0, rt2} -> {rt2, rt0}) uses upgrade path. */
      struct hk_pass_merge_pass_desc perm = prev;
      perm.color[0] = prev.color[1];
      perm.color[1] = prev.color[0];
      CHECK(hk_pass_merge_eval_subset_ex(AGX_CHIP_G17P, &prev, &perm, true,
                                         &res) == NULL);
      CHECK(res.color_upgraded);
      CHECK(res.prev_to_next_color[0] == 1 && res.prev_to_next_color[1] == 0);
      CHECK(res.added_color_mask == 0);

      /* Negative: MSAA refuses upgrade. */
      struct hk_pass_merge_pass_desc bad_p = prev, bad_n = next;
      bad_p.samples = bad_n.samples = 4;
      CHECK(hk_pass_merge_eval_subset_ex(AGX_CHIP_G17P, &bad_p, &bad_n, true,
                                         &res) != NULL);

      /* Negative: added color with DONT_CARE+NONE refused. */
      bad_n = next;
      bad_n.color[4].load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      bad_n.color[4].store_op = VK_ATTACHMENT_STORE_OP_NONE;
      CHECK(hk_pass_merge_eval_subset_ex(AGX_CHIP_G17P, &prev, &bad_n, true,
                                         &res) != NULL);

      /* Negative: added stencil with feedback loop refused. */
      bad_n = next;
      bad_n.stencil.feedback_loop = true;
      CHECK(hk_pass_merge_eval_subset_ex(AGX_CHIP_G17P, &prev, &bad_n, true,
                                         &res) != NULL);

      /* Secondary CBs support superset upgrade (color, depth, stencil) and
       * remapped subsets just like primary passes. */
      struct hk_pass_merge_pass_desc sec_p = prev, sec_n = next;
      sec_p.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
      sec_n.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
      sec_p.depth = (struct hk_pass_merge_att_desc){0};
      sec_n.depth = (struct hk_pass_merge_att_desc){
         .iview = (const void *)0x400,
         .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
         .store_op = VK_ATTACHMENT_STORE_OP_NONE,
         .samples = 1,
      };
      CHECK(hk_pass_merge_eval_subset_ex(AGX_CHIP_G17P, &sec_p, &sec_n, true,
                                         &res) == NULL);
      CHECK(res.color_upgraded && res.depth_added && res.stencil_added);
      CHECK(res.prev_to_next_color[0] == 0 && res.prev_to_next_color[1] == 2);

      /* Remapped subset back from 8RT -> {rt0, rt2} with secondary CBs. */
      struct hk_pass_merge_pass_desc sec_sub = sec_p;
      sec_sub.depth = sec_n.depth;
      sec_sub.stencil = sec_n.stencil;
      CHECK(hk_pass_merge_eval_subset_ex(AGX_CHIP_G17P, &sec_n, &sec_sub, false,
                                         &res) == NULL);
      CHECK(res.is_subset && res.color_remapped);
      CHECK(res.color_tile_to_api[0] == 0 && res.color_tile_to_api[2] == 1);
   }

   /* Colour attachments that an instance leaves alone are unbound for a
    * continuation only when intra-pass local read is impossible: NONE/NONE,
    * no resolve, no feedback-loop or local-read layout, and nothing chained
    * that asks for work. Depth and stencil are never unbound. */
   {
      const VkImageView view = (VkImageView)(uintptr_t)0x300;
      const VkRenderingAttachmentInfo none = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_NONE,
         .storeOp = VK_ATTACHMENT_STORE_OP_NONE,
      };
      VkRenderingAttachmentInfo load = none;
      load.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;

      CHECK(hk_pass_merge_color_att_unaccessed(&none));
      CHECK(!hk_pass_merge_color_att_unaccessed(NULL));

      VkRenderingAttachmentInfo a = none;
      a.imageView = VK_NULL_HANDLE;
      CHECK(!hk_pass_merge_color_att_unaccessed(&a));

      a = none;
      a.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      CHECK(hk_pass_merge_color_att_unaccessed(&a));

      a = none;
      a.imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
      CHECK(!hk_pass_merge_color_att_unaccessed(&a));

      a = none;
      a.imageLayout = VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ;
      CHECK(!hk_pass_merge_color_att_unaccessed(&a));

      const VkAttachmentLoadOp loads[] = {
         VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_LOAD_OP_CLEAR,
         VK_ATTACHMENT_LOAD_OP_DONT_CARE};
      for (unsigned i = 0; i < sizeof(loads) / sizeof(loads[0]); ++i) {
         a = none;
         a.loadOp = loads[i];
         CHECK(!hk_pass_merge_color_att_unaccessed(&a));
      }
      const VkAttachmentStoreOp stores[] = {VK_ATTACHMENT_STORE_OP_STORE,
                                            VK_ATTACHMENT_STORE_OP_DONT_CARE};
      for (unsigned i = 0; i < sizeof(stores) / sizeof(stores[0]); ++i) {
         a = none;
         a.storeOp = stores[i];
         CHECK(!hk_pass_merge_color_att_unaccessed(&a));
      }
      a = none;
      a.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
      CHECK(!hk_pass_merge_color_att_unaccessed(&a));

      VkAttachmentFeedbackLoopInfoEXT loop = {
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_FEEDBACK_LOOP_INFO_EXT,
         .feedbackLoopEnable = VK_TRUE,
      };
      a = none;
      a.pNext = &loop;
      CHECK(!hk_pass_merge_color_att_unaccessed(&a));
      loop.feedbackLoopEnable = VK_FALSE;
      CHECK(hk_pass_merge_color_att_unaccessed(&a));

      VkRenderingAttachmentFlagsInfoKHR att_flags = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR,
         .flags = VK_RENDERING_ATTACHMENT_INPUT_ATTACHMENT_FEEDBACK_BIT_KHR,
      };
      a = none;
      a.pNext = &att_flags;
      CHECK(!hk_pass_merge_color_att_unaccessed(&a));
      att_flags.flags = 0;
      CHECK(hk_pass_merge_color_att_unaccessed(&a));

      /* Nothing to unbind: the info itself comes back. */
      struct hk_pass_merge_accessed out;
      VkRenderingAttachmentInfo color[3] = {load, load, load};
      VkRenderingInfo info = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT,
         .layerCount = 1,
         .colorAttachmentCount = 3,
         .pColorAttachments = color,
         .pDepthAttachment = &load,
         .pStencilAttachment = NULL,
      };
      CHECK(hk_pass_merge_accessed_info(&info, true, &out) == &info);

      /* Only unaccessed colour slots are unbound when allowed. */
      color[1] = none;
      const VkRenderingInfo *got =
         hk_pass_merge_accessed_info(&info, true, &out);
      CHECK(got == &out.info && got->pColorAttachments == out.color);
      CHECK(got->colorAttachmentCount == 3 && got->flags == info.flags);
      CHECK(got->pColorAttachments[0].imageView == view);
      CHECK(got->pColorAttachments[1].imageView == VK_NULL_HANDLE);
      CHECK(got->pColorAttachments[2].imageView == view);
      CHECK(got->pDepthAttachment == &load && !got->pStencilAttachment);
      CHECK(color[1].imageView == view);

      /* When intra-pass local read is possible, colour slots stay bound. */
      CHECK(hk_pass_merge_accessed_info(&info, false, &out) == &info);

      /* Suspending and resuming passes never unbind colour slots. */
      info.flags = VK_RENDERING_SUSPENDING_BIT;
      CHECK(hk_pass_merge_accessed_info(&info, true, &out) == &info);
      info.flags = VK_RENDERING_RESUMING_BIT;
      CHECK(hk_pass_merge_accessed_info(&info, true, &out) == &info);
      info.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;

      /* Depth and stencil are NEVER unbound even when NONE/NONE: intra-pass
       * write-then-test is valid Vulkan without any barrier or extension. */
      color[1] = load;
      info.pStencilAttachment = &none;
      CHECK(hk_pass_merge_accessed_info(&info, true, &out) == &info);
      info.pDepthAttachment = &none;
      info.pStencilAttachment = &load;
      CHECK(hk_pass_merge_accessed_info(&info, true, &out) == &info);
      info.pStencilAttachment = &none;
      CHECK(hk_pass_merge_accessed_info(&info, true, &out) == &info);

      /* Even when a colour slot IS unbound, NONE/NONE depth and stencil stay
       * intact on the returned VkRenderingInfo. */
      color[1] = none;
      got = hk_pass_merge_accessed_info(&info, true, &out);
      CHECK(got == &out.info && got->pColorAttachments == out.color);
      CHECK(got->pColorAttachments[1].imageView == VK_NULL_HANDLE);
      CHECK(got->pDepthAttachment == &none);
      CHECK(got->pStencilAttachment == &none);

      info.colorAttachmentCount = HK_PASS_MERGE_MAX_COLOR + 1;
      CHECK(hk_pass_merge_accessed_info(&info, true, &out) == &info);
   }

   printf("hk_pass_merge policy: %u checks passed\n", checks);
   return 0;
}
