/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "util/format/u_format.h"
#include "agx_tilebuffer.h"
#include "agx_bg_eot_key.h"
#include "agx3b_compression.h"
#include "layout/layout.h"

#include <vector>
#include <gtest/gtest.h>

extern "C" {
#include "aurora/compiler/agx_compile.h"
#include "compiler/nir/nir_builder.h"
}

struct test {
   const char *name;
   uint8_t nr_samples;
   enum pipe_format formats[8];
   struct agx_tilebuffer_layout layout;
   uint32_t total_size;
};

/* clang-format off */
struct test tests[] = {
   {
      "Simple test",
      1,
      { PIPE_FORMAT_R8G8B8A8_UNORM },
      {
         ._offset_B = { 0 },
         .sample_size_B = 8,
         .nr_samples = 1,
         .tile_size = 32 * 32,
      },
      8192
   },
   {
      "MSAA 2x",
      2,
      { PIPE_FORMAT_R8G8B8A8_UNORM },
      {
         ._offset_B = { 0 },
         .sample_size_B = 8,
         .nr_samples = 2,
         .tile_size = 32 * 32,
      },
      16384
   },
   {
      "MSAA 4x",
      4,
      { PIPE_FORMAT_R8G8B8A8_UNORM },
      {
         ._offset_B = { 0 },
         .sample_size_B = 8,
         .nr_samples = 4,
         .tile_size = 32 * 16,
      },
      16384
   },
   {
      "MRT",
      1,
      {
         PIPE_FORMAT_R16_SINT,
         PIPE_FORMAT_R32G32_FLOAT,
         PIPE_FORMAT_R8_SINT,
         PIPE_FORMAT_R32G32_SINT,
      },
      {
         ._offset_B = { 16, 0, 18, 8 },
         .sample_size_B = 24,
         .nr_samples = 1,
         .tile_size = 32 * 32,
      },
      24576
   },
   {
      "MRT with MSAA 2x",
      2,
      {
         PIPE_FORMAT_R16_SINT,
         PIPE_FORMAT_R32G32_FLOAT,
         PIPE_FORMAT_R8_SINT,
         PIPE_FORMAT_R32G32_SINT,
      },
      {
         ._offset_B = { 16, 0, 18, 8 },
         .sample_size_B = 24,
         .nr_samples = 2,
         .tile_size = 32 * 16,
      },
      24576
   },
   {
      "MRT with MSAA 4x",
      4,
      {
         PIPE_FORMAT_R16_SINT,
         PIPE_FORMAT_R32G32_FLOAT,
         PIPE_FORMAT_R8_SINT,
         PIPE_FORMAT_R32G32_SINT,
      },
      {
         ._offset_B = { 16, 0, 18, 8 },
         .sample_size_B = 24,
         .nr_samples = 4,
         .tile_size = 16 * 16,
      },
      24576
   },
   {
      "MRT test requiring 2 alignment on the second RT",
      1,
      { PIPE_FORMAT_R8_UNORM, PIPE_FORMAT_R16G16_SNORM },
      {
         ._offset_B = { 4, 0 },
         .sample_size_B = 8,
         .nr_samples = 1,
         .tile_size = 32 * 32,
      },
      8192
   },
   {
      "Simple MRT test requiring 4 alignment on the second RT",
      1,
      { PIPE_FORMAT_R8_UNORM, PIPE_FORMAT_R10G10B10A2_UNORM },
      {
         ._offset_B = { 4, 0 },
         .sample_size_B = 8,
         .nr_samples = 1,
         .tile_size = 32 * 32,
      },
      8192
   },
   {
      "MRT test that requires spilling to consider alignment requirements",
      4,
      {
         PIPE_FORMAT_R32_FLOAT,
         PIPE_FORMAT_R32_FLOAT,
         PIPE_FORMAT_R32_FLOAT,
         PIPE_FORMAT_R32_FLOAT,
         PIPE_FORMAT_R32_FLOAT,
         PIPE_FORMAT_R32_FLOAT,
         PIPE_FORMAT_R32_FLOAT,
         PIPE_FORMAT_R32_FLOAT,
      },
      {
         .spilled = { false, false, false, false, false, false, true, true },
         ._offset_B = { 0, 4, 8, 12, 16, 20, 0, 0},
         .sample_size_B = 24,
         .nr_samples = 4,
         .tile_size = 16 * 16,
      },
      24576
   },

};
/* clang-format on */

TEST(Tilebuffer, Layouts)
{
   for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i) {
      unsigned nr_cbufs;

      for (nr_cbufs = 0; nr_cbufs < ARRAY_SIZE(tests[i].formats) &&
                         tests[i].formats[nr_cbufs] != PIPE_FORMAT_NONE;
           ++nr_cbufs)
         ;

      struct agx_tilebuffer_layout actual = agx_build_tilebuffer_layout(
         tests[i].formats, nr_cbufs, tests[i].nr_samples, false);

      ASSERT_EQ(tests[i].layout.sample_size_B, actual.sample_size_B)
         << tests[i].name;
      ASSERT_EQ(tests[i].layout.nr_samples, actual.nr_samples) << tests[i].name;
      ASSERT_EQ(tests[i].layout.tile_size, actual.tile_size) << tests[i].name;
      ASSERT_EQ(tests[i].total_size, agx_tilebuffer_total_size(&tests[i].layout))
         << tests[i].name;

      for (unsigned j = 0; j < 8; ++j) {
         ASSERT_EQ(tests[i].layout._offset_B[j], actual._offset_B[j])
            << tests[i].name << ", render target " << j;
      }
   }
}

TEST(Tilebuffer, G17PUnorm8MultisampleLayouts)
{
   /* The allocator keeps a minimal MSAA slot even without colour output. */
   const enum pipe_format none = PIPE_FORMAT_NONE;
   for (unsigned samples : {2u, 4u}) {
      auto tib = agx_build_tilebuffer_layout(&none, 0, samples, false);
      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));
      EXPECT_EQ(tib.sample_size_B, 8u);
      tib.sample_size_B = 16;
      EXPECT_FALSE(agx_g17p_rt0_tile_layout_supported(&tib));
   }

   const enum pipe_format formats[] = {
      PIPE_FORMAT_R8_UNORM,
      PIPE_FORMAT_R8G8_UNORM,
      PIPE_FORMAT_R8G8B8A8_UNORM,
   };
   for (enum pipe_format format : formats) {
      for (unsigned samples : {2u, 4u}) {
         auto tib = agx_build_tilebuffer_layout(&format, 1, samples, false);
         EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));
         EXPECT_EQ(agx_tilebuffer_physical_format(&tib, 0), PIPE_FORMAT_R8_UNORM);
         EXPECT_EQ(tib.sample_size_B, 8u);
         EXPECT_EQ(agx_tilebuffer_offset_B(&tib, 0), 0u);
         EXPECT_LT(agx_tilebuffer_total_size(&tib), 32768u);
      }
   }
}

TEST(Tilebuffer, G17PDualRenderTargets)
{
   enum pipe_format wboit[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R8_UNORM,
   };
   struct agx_tilebuffer_layout tib =
      agx_build_tilebuffer_layout(wboit, 2, 1, false);
   EXPECT_EQ(agx_g17p_classify_mrt(&tib), AGX_G17P_MRT_WBOIT);
   EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));
   EXPECT_EQ(agx_tilebuffer_offset_B(&tib, 0), 0u);
   EXPECT_EQ(agx_tilebuffer_offset_B(&tib, 1), 8u);

   enum pipe_format rgba8[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_R8G8B8A8_UNORM,
   };
   tib = agx_build_tilebuffer_layout(rgba8, 2, 1, false);
   EXPECT_EQ(agx_g17p_classify_mrt(&tib), AGX_G17P_MRT_RGBA8);
   EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));
   EXPECT_EQ(agx_tilebuffer_offset_B(&tib, 1), 4u);

   enum pipe_format rgba8_aliases[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R8G8B8X8_UNORM,
      PIPE_FORMAT_B8G8R8A8_UNORM,
   };
   tib = agx_build_tilebuffer_layout(rgba8_aliases, 2, 1, false);
   EXPECT_EQ(agx_g17p_classify_mrt(&tib), AGX_G17P_MRT_RGBA8);
   EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));
   EXPECT_EQ(agx_tilebuffer_offset_B(&tib, 1), 4u);

   /* Multisample layouts take the mixed-format programs. */
   tib = agx_build_tilebuffer_layout(wboit, 2, 2, false);
   EXPECT_EQ(agx_g17p_classify_mrt(&tib), AGX_G17P_MRT_MIXED);
   EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));

   tib = agx_build_tilebuffer_layout(wboit, 2, 1, false);
   tib._offset_B[1] = 4;
   EXPECT_EQ(agx_g17p_classify_mrt(&tib), AGX_G17P_MRT_NONE);

   tib = agx_build_tilebuffer_layout(wboit, 2, 1, false);
   tib.spilled[1] = true;
   EXPECT_EQ(agx_g17p_classify_mrt(&tib), AGX_G17P_MRT_NONE);
   EXPECT_FALSE(agx_g17p_rt0_tile_layout_supported(&tib));

   /* A third target of another format uses the mixed-format layout. */
   enum pipe_format three_targets[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R8_UNORM,
      PIPE_FORMAT_R8_UNORM,
   };
   tib = agx_build_tilebuffer_layout(three_targets, 3, 1, false);
   EXPECT_EQ(agx_g17p_classify_mrt(&tib), AGX_G17P_MRT_MIXED);
   EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));

   EXPECT_EQ(agx_g17p_classify_mrt(nullptr), AGX_G17P_MRT_NONE);
}

TEST(Tilebuffer, G17PCompactsSparseRGBA8Attachments)
{
   enum pipe_format sparse[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_NONE,
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_NONE,
      PIPE_FORMAT_B8G8R8A8_UNORM,
   };
   const struct agx_tilebuffer_layout source =
      agx_build_tilebuffer_layout(sparse, 4, 1, false);
   struct agx_tilebuffer_layout compact;
   uint8_t map[AGX_MAX_RENDER_TARGETS] = {0};
   ASSERT_EQ(agx_tilebuffer_compact(&source, &compact, map), 2u);
   EXPECT_EQ(map[0], 1u);
   EXPECT_EQ(map[1], 3u);
   EXPECT_EQ(compact.logical_format[0], PIPE_FORMAT_R8G8B8A8_UNORM);
   EXPECT_EQ(compact.logical_format[1], PIPE_FORMAT_B8G8R8A8_UNORM);
   EXPECT_EQ(compact._offset_B[0], 0u);
   EXPECT_EQ(compact._offset_B[1], 4u);
   EXPECT_EQ(agx_g17p_classify_mrt(&source), AGX_G17P_MRT_RGBA8);
   EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&source));

   for (unsigned count : {3u, 4u}) {
      enum pipe_format rgba8[AGX_MAX_RENDER_TARGETS] = {
         PIPE_FORMAT_R8G8B8A8_UNORM,
         PIPE_FORMAT_R8G8B8A8_UNORM,
         PIPE_FORMAT_R8G8B8A8_UNORM,
         PIPE_FORMAT_R8G8B8A8_UNORM,
      };
      struct agx_tilebuffer_layout tib =
         agx_build_tilebuffer_layout(rgba8, count, 1, false);
      EXPECT_EQ(agx_g17p_classify_mrt(&tib), AGX_G17P_MRT_RGBA8);
      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));
   }

   enum pipe_format none[AGX_MAX_RENDER_TARGETS] = {PIPE_FORMAT_NONE};
   struct agx_tilebuffer_layout attachmentless =
      agx_build_tilebuffer_layout(none, 1, 0, false);
   EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&attachmentless));
   EXPECT_EQ(attachmentless.nr_samples, 0u);
}

TEST(Tilebuffer, G17PNarrowSRGB)
{
   for (enum pipe_format format : {PIPE_FORMAT_R8_SRGB,
                                   PIPE_FORMAT_R8G8_SRGB}) {
      enum pipe_format formats[AGX_MAX_RENDER_TARGETS] = {format};
      struct agx_tilebuffer_layout tib =
         agx_build_tilebuffer_layout(formats, 1, 1, false);

      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));
      EXPECT_EQ(tib.sample_size_B, 8);
      EXPECT_EQ(agx_tilebuffer_offset_B(&tib, 0), 0);
      EXPECT_EQ(agx_tilebuffer_physical_format(&tib, 0),
                PIPE_FORMAT_R8G8B8A8_SRGB);
      EXPECT_EQ(agx_g17p_rt0_pbe_format(format), util_format_linear(format));

      tib.spilled[0] = true;
      EXPECT_FALSE(agx_g17p_rt0_tile_layout_supported(&tib));

      tib = agx_build_tilebuffer_layout(formats, 1, 1, true);
      EXPECT_FALSE(agx_g17p_rt0_tile_layout_supported(&tib));

      /* These narrow sRGB targets share the R8G8B8A8_SRGB physical tile, and
       * KHR-GL30.framebuffer_blit.multisampled_to_singlesampled_blit_color_config
       * exercises that tile at four samples through GL_SRGB8_ALPHA8. */
      for (unsigned samples : {2u, 4u}) {
         tib = agx_build_tilebuffer_layout(formats, 1, samples, false);
         EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));
      }

      formats[1] = format;
      tib = agx_build_tilebuffer_layout(formats, 2, 1, false);
      EXPECT_EQ(agx_g17p_classify_mrt(&tib), AGX_G17P_MRT_MIXED);
      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));
   }
}

/* These formats are RGBA8 with another order of the channels in memory. Only the
 * image descriptors know about that, the tile is the same. OpenGL renders to
 * A8R8G8B8 and A8B8G8R8 (GL_UNSIGNED_INT_8_8_8_8).
 */
TEST(Tilebuffer, RGBA8ChannelOrders)
{
   static const enum pipe_format orders[][2] = {
      {PIPE_FORMAT_A8R8G8B8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM},
      {PIPE_FORMAT_A8B8G8R8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM},
      {PIPE_FORMAT_X8R8G8B8_UNORM, PIPE_FORMAT_R8G8B8X8_UNORM},
      {PIPE_FORMAT_X8B8G8R8_UNORM, PIPE_FORMAT_R8G8B8X8_UNORM},
      {PIPE_FORMAT_A8R8G8B8_SNORM, PIPE_FORMAT_R8G8B8A8_SNORM},
      {PIPE_FORMAT_A8B8G8R8_SNORM, PIPE_FORMAT_R8G8B8A8_SNORM},
      {PIPE_FORMAT_X8R8G8B8_SNORM, PIPE_FORMAT_R8G8B8X8_SNORM},
      {PIPE_FORMAT_X8B8G8R8_SNORM, PIPE_FORMAT_R8G8B8X8_SNORM},
      {PIPE_FORMAT_A8R8G8B8_SRGB, PIPE_FORMAT_R8G8B8A8_SRGB},
      {PIPE_FORMAT_A8B8G8R8_SRGB, PIPE_FORMAT_R8G8B8A8_SRGB},
      {PIPE_FORMAT_X8R8G8B8_SRGB, PIPE_FORMAT_R8G8B8X8_SRGB},
      {PIPE_FORMAT_X8B8G8R8_SRGB, PIPE_FORMAT_R8G8B8X8_SRGB},
   };
   for (const auto &pair : orders) {
      const char *name = util_format_name(pair[0]);
      EXPECT_EQ(ail_pixel_format[pair[0]].renderable,
                ail_pixel_format[pair[1]].renderable) << name;
      EXPECT_EQ(agx_g17p_mrt_eot_selector(pair[0]),
                agx_g17p_mrt_eot_selector(pair[1])) << name;
      EXPECT_EQ(agx_g18g_native_mixed_eot_class(pair[0]),
                agx_g18g_native_mixed_eot_class(pair[1])) << name;

      enum pipe_format formats[AGX_MAX_RENDER_TARGETS] = {pair[0]};
      for (unsigned samples : {1, 4}) {
         const auto one = agx_build_tilebuffer_layout(formats, 1, samples, false);
         EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&one)) << name;
      }

      formats[1] = PIPE_FORMAT_R16G16B16A16_FLOAT;
      const auto two = agx_build_tilebuffer_layout(formats, 2, 1, false);
      EXPECT_EQ(agx_g17p_classify_mrt(&two), AGX_G17P_MRT_MIXED) << name;
      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&two)) << name;

      const auto m6 = agx_build_tilebuffer_layout_g18_mixed(formats, 2);
      EXPECT_EQ(agx_g18g_native_mixed_mask(&m6), 0x3u) << name;
   }
}

TEST(Tilebuffer, G17PAllRGBA8AttachmentMasksUseCompactStorage)
{
   for (unsigned mask = 1; mask < 256; ++mask) {
      SCOPED_TRACE(mask);
      enum pipe_format formats[AGX_MAX_RENDER_TARGETS] = {};
      for (unsigned rt = 0; rt < AGX_MAX_RENDER_TARGETS; ++rt) {
         if (mask & (1u << rt))
            formats[rt] = PIPE_FORMAT_R8G8B8A8_UNORM;
      }
      auto tib = agx_build_tilebuffer_layout(formats, 8, 1, false);
      EXPECT_EQ(agx_g17p_rgba8_mrt_mask(&tib), mask);
      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));
      unsigned active = 0, last = 0;
      for (unsigned rt = 0; rt < AGX_MAX_RENDER_TARGETS; ++rt) {
         if (!(mask & (1u << rt)))
            continue;
         EXPECT_EQ(agx_tilebuffer_offset_B(&tib, rt), 4 * active++);
         EXPECT_LT(agx_tilebuffer_offset_B(&tib, rt), tib.sample_size_B);
         last = rt;
      }
      tib._offset_B[last] += 4;
      EXPECT_EQ(agx_g17p_rgba8_mrt_mask(&tib), 0u);
   }
   EXPECT_EQ(agx_g17p_rgba8_mrt_mask(nullptr), 0u);
}

TEST(Tilebuffer, G17PDenseWideRGBA8RenderTargets)
{
   enum pipe_format formats[AGX_MAX_RENDER_TARGETS];
   for (auto &format : formats)
      format = PIPE_FORMAT_R8G8B8A8_UNORM;

   for (unsigned count = 3; count <= AGX_MAX_RENDER_TARGETS; ++count) {
      auto tib = agx_build_tilebuffer_layout(formats, count, 1, false);
      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));
      EXPECT_EQ(tib.sample_size_B, ((4 * count + 7) & ~7u));
      EXPECT_EQ(tib.tile_size, count >= 7 ? 32 * 16 : 32 * 32);
      for (unsigned rt = 0; rt < count; ++rt)
         EXPECT_EQ(agx_tilebuffer_offset_B(&tib, rt), 4 * rt);
   }
}

TEST(Tilebuffer, G17PRGB565EOTKey)
{
   struct agx_shader_key key = {};

   /* Seed an unrelated format first: configuring a new EOT format must clear
    * the I32 admission rather than inheriting a stale cache key. */
   agx_g17p_configure_rt0_eot_key(PIPE_FORMAT_R32G32_UINT, &key);
   EXPECT_EQ(key.g17p_rt0_eot_words, 2);
   EXPECT_TRUE(key.g17p_rt0_eot_i32);

   /* RGB565 keeps RGBA16F's two 16-bit float words and its selector. */
   for (enum pipe_format format : {PIPE_FORMAT_R5G6B5_UNORM,
                                   PIPE_FORMAT_B5G6R5_UNORM,
                                   PIPE_FORMAT_R16G16B16A16_FLOAT}) {
      agx_g17p_configure_rt0_eot_key(format, &key);
      EXPECT_EQ(key.g17p_rt0_eot_words, 2);
      EXPECT_FALSE(key.g17p_rt0_eot_i32);
      EXPECT_EQ(agx_g17p_mrt_eot_selector(format), 0x15);
   }

   agx_g17p_configure_rt0_eot_key(PIPE_FORMAT_R8G8B8A8_UNORM, &key);
   EXPECT_EQ(key.g17p_rt0_eot_words, 0);
}

TEST(Tilebuffer, G17PPacked16EOTKey)
{
   struct agx_shader_key key = {};
   const enum pipe_format packed[] = {
      /* Vulkan R5G5B5A1/B5G5R5A1 use these low-alpha Gallium forms. */
      PIPE_FORMAT_A1B5G5R5_UNORM,
      PIPE_FORMAT_A1R5G5B5_UNORM,
      PIPE_FORMAT_R5G5B5A1_UNORM,
      PIPE_FORMAT_B5G5R5A1_UNORM,
      PIPE_FORMAT_R5G5B5X1_UNORM,
      PIPE_FORMAT_B5G5R5X1_UNORM,
      PIPE_FORMAT_R4G4B4A4_UNORM,
      PIPE_FORMAT_B4G4R4A4_UNORM,
      PIPE_FORMAT_A4B4G4R4_UNORM,
      PIPE_FORMAT_A4R4G4B4_UNORM,
   };

   for (enum pipe_format format : packed) {
      enum pipe_format formats[AGX_MAX_RENDER_TARGETS] = {format};
      struct agx_tilebuffer_layout tib =
         agx_build_tilebuffer_layout(formats, 1, 1, false);

      EXPECT_EQ(agx_tilebuffer_physical_format(&tib, 0),
                PIPE_FORMAT_R16_FLOAT);
      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));

      agx_g17p_configure_rt0_eot_key(format, &key);
      EXPECT_EQ(key.g17p_rt0_eot_words, 2);
      EXPECT_FALSE(key.g17p_rt0_eot_i32);
   }
}

TEST(Tilebuffer, G17PSpecialFormatEOTKey)
{
   static const struct {
      enum pipe_format logical;
      enum pipe_format physical;
   } formats[] = {
      {PIPE_FORMAT_R16G16B16X16_FLOAT, PIPE_FORMAT_R16_FLOAT},
      {PIPE_FORMAT_R16G16B16X16_UINT, PIPE_FORMAT_R16_UINT},
      {PIPE_FORMAT_R16G16B16X16_SINT, PIPE_FORMAT_R16_UINT},
   };

   for (const auto &format : formats) {
      enum pipe_format rt[AGX_MAX_RENDER_TARGETS] = {format.logical};
      struct agx_tilebuffer_layout tib =
         agx_build_tilebuffer_layout(rt, 1, 1, false);
      EXPECT_EQ(tib.sample_size_B, 8);
      EXPECT_EQ(agx_tilebuffer_physical_format(&tib, 0), format.physical);
      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));

      struct agx_shader_key key = {};
      agx_g17p_configure_rt0_eot_key(format.logical, &key);
      EXPECT_EQ(key.g17p_rt0_eot_words, 2);
      EXPECT_EQ(agx_g17p_mrt_eot_selector(format.logical), 0x15);

      /* Multisample admission follows the physical tilebuffer format, and
       * R16_FLOAT is one of the families the four-sample hardware sweep
       * covers. R16_UINT is not. */
      tib = agx_build_tilebuffer_layout(rt, 1, 2, false);
      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));
   }

   enum pipe_format packed_float[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R11G11B10_FLOAT,
   };
   struct agx_tilebuffer_layout tib =
      agx_build_tilebuffer_layout(packed_float, 1, 1, false);
   EXPECT_EQ(tib.sample_size_B, 8);
   EXPECT_EQ(agx_tilebuffer_physical_format(&tib, 0),
             PIPE_FORMAT_R11G11B10_FLOAT);
   EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));

   struct agx_shader_key key = {};
   agx_g17p_configure_rt0_eot_key(PIPE_FORMAT_R11G11B10_FLOAT, &key);
   EXPECT_EQ(key.g17p_rt0_eot_words, 1);
   EXPECT_TRUE(key.g17p_rt0_eot_i32);
   EXPECT_EQ(agx_g17p_rt0_pbe_format(PIPE_FORMAT_R11G11B10_FLOAT),
             PIPE_FORMAT_R32_UINT);
   EXPECT_EQ(agx_g17p_rt0_pbe_format(PIPE_FORMAT_R8G8B8A8_SRGB),
             PIPE_FORMAT_R8G8B8A8_UNORM);
   EXPECT_EQ(agx_g17p_rt0_pbe_format(PIPE_FORMAT_R10G10B10A2_UNORM),
             PIPE_FORMAT_R10G10B10A2_UNORM);

   /* The packed float tile is eight bytes per sample at any sample count, and
    * KHR-GL30.framebuffer_blit.multisampled_to_singlesampled_blit_color_config
    * exercises it at four samples through GL_R11F_G11F_B10F. Layering is a
    * separate contract and stays refused. */
   tib = agx_build_tilebuffer_layout(packed_float, 1, 2, false);
   EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));
   tib = agx_build_tilebuffer_layout(packed_float, 1, 1, true);
   EXPECT_FALSE(agx_g17p_rt0_tile_layout_supported(&tib));

   /* Beside other targets at four samples it takes the mixed multi-target
    * programs with the W32 selector, as RGB9E5 does (Transport Fever 3). */
   enum pipe_format packed_mrt[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R11G11B10_FLOAT,
   };
   tib = agx_build_tilebuffer_layout_with_limits(
      packed_mrt, 2, 4, false, AGX_G17P_MAX_BYTES_PER_SAMPLE, 32768, 2048);
   EXPECT_EQ(tib.sample_size_B, 8);
   EXPECT_EQ(agx_g17p_classify_mrt(&tib), AGX_G17P_MRT_MIXED);
   EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));

   /* RGB9E5 is packed natively into the same raw tile word. */
   enum pipe_format rgb9e5[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R9G9B9E5_FLOAT,
   };
   tib = agx_build_tilebuffer_layout(rgb9e5, 1, 1, false);
   EXPECT_EQ(tib.sample_size_B, 8);
   EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));
   key = {};
   agx_g17p_configure_rt0_eot_key(PIPE_FORMAT_R9G9B9E5_FLOAT, &key);
   EXPECT_EQ(key.g17p_rt0_eot_words, 1);
   EXPECT_TRUE(key.g17p_rt0_eot_i32);
   EXPECT_EQ(agx_g17p_rt0_pbe_format(PIPE_FORMAT_R9G9B9E5_FLOAT),
             PIPE_FORMAT_R32_UINT);
   tib = agx_build_tilebuffer_layout(rgb9e5, 1, 4, false);
   EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));
   tib = agx_build_tilebuffer_layout(rgb9e5, 1, 1, true);
   EXPECT_FALSE(agx_g17p_rt0_tile_layout_supported(&tib));
}

TEST(Tilebuffer, G17PRGBX8IntegerEOTKey)
{
   const enum pipe_format formats[] = {
      PIPE_FORMAT_R8G8B8X8_UINT,
      PIPE_FORMAT_R8G8B8A8_UINT,
      PIPE_FORMAT_B8G8R8X8_UINT,
      PIPE_FORMAT_B8G8R8A8_UINT,
      PIPE_FORMAT_R8G8B8X8_SINT,
      PIPE_FORMAT_R8G8B8A8_SINT,
      PIPE_FORMAT_B8G8R8X8_SINT,
      PIPE_FORMAT_B8G8R8A8_SINT,
   };

   for (enum pipe_format format : formats) {
      enum pipe_format rt[AGX_MAX_RENDER_TARGETS] = {format};
      struct agx_tilebuffer_layout tib =
         agx_build_tilebuffer_layout(rt, 1, 1, false);
      EXPECT_EQ(tib.sample_size_B, 8);
      EXPECT_EQ(agx_tilebuffer_physical_format(&tib, 0),
                PIPE_FORMAT_R8_UINT);
      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));

      struct agx_shader_key key = {};
      agx_g17p_configure_rt0_eot_key(format, &key);
      EXPECT_EQ(key.g17p_rt0_eot_words, 1);
      EXPECT_FALSE(key.g17p_rt0_eot_i32);
   }
}

TEST(Tilebuffer, G17PRGBX8Multisample)
{
   for (enum pipe_format format : {PIPE_FORMAT_R8G8B8X8_UNORM,
                                   PIPE_FORMAT_B8G8R8X8_UNORM}) {
      enum pipe_format rt[AGX_MAX_RENDER_TARGETS] = {format};
      for (unsigned samples : {2u, 4u}) {
         struct agx_tilebuffer_layout tib =
            agx_build_tilebuffer_layout(rt, 1, samples, false);
         EXPECT_EQ(tib.sample_size_B, 8);
         EXPECT_EQ(agx_tilebuffer_physical_format(&tib, 0),
                   PIPE_FORMAT_R8_UNORM);
         EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));
      }
   }
}

TEST(Tilebuffer, G17PRGB32EOTKey)
{
   static const struct {
      enum pipe_format logical;
      bool signed_format;
   } formats[] = {
      {PIPE_FORMAT_R32G32B32X32_FLOAT, false},
      {PIPE_FORMAT_R32G32B32X32_UINT, false},
      {PIPE_FORMAT_R32G32B32X32_SINT, true},
   };

   for (const auto &format : formats) {
      enum pipe_format rt[AGX_MAX_RENDER_TARGETS] = {format.logical};
      struct agx_tilebuffer_layout tib =
         agx_build_tilebuffer_layout(rt, 1, 1, false);
      EXPECT_EQ(tib.sample_size_B, 16);
      EXPECT_EQ(agx_tilebuffer_physical_format(&tib, 0), PIPE_FORMAT_R32_UINT);
      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));

      struct agx_shader_key key = {};
      agx_g17p_configure_rt0_eot_key(format.logical, &key);
      EXPECT_EQ(key.g17p_rt0_eot_words, 4);
      EXPECT_TRUE(key.g17p_rt0_eot_i32);
      EXPECT_EQ(key.g17p_rt0_eot_i32_four_words, !format.signed_format);
      EXPECT_EQ(key.g17p_rt0_eot_i32_signed_four_words,
                format.signed_format);

      /* Apple stores the 32-bit tile at every sample count with the same
       * lstcol it uses at one: metal-nt -arch applegpu_g17p on one
       * RGBA32Float attachment fed by a multisample read emits
       * e71654000000012e00000000 at one sample and e71654000000082e08000008
       * at four. KHR-GL33.texture_size_promotion renders to it. */
      tib = agx_build_tilebuffer_layout(rt, 1, 2, false);
      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));
      tib = agx_build_tilebuffer_layout(rt, 1, 1, true);
      EXPECT_FALSE(agx_g17p_rt0_tile_layout_supported(&tib));
   }

   /* Compact three-lane RGB32 is an emulated texture-buffer-only format, not
    * the four-lane RGBX render-target family admitted above. */
   enum pipe_format compact[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R32G32B32_FLOAT,
   };
   struct agx_tilebuffer_layout tib =
      agx_build_tilebuffer_layout(compact, 1, 1, false);
   EXPECT_EQ(agx_tilebuffer_physical_format(&tib, 0), PIPE_FORMAT_NONE);
   EXPECT_FALSE(agx_g17p_rt0_tile_layout_supported(&tib));

   struct agx_shader_key key = {};
   agx_g17p_configure_rt0_eot_key(PIPE_FORMAT_R32G32B32_FLOAT, &key);
   EXPECT_EQ(key.g17p_rt0_eot_words, 0);
   EXPECT_FALSE(key.g17p_rt0_eot_i32);
}

TEST(Tilebuffer, IndependentNativeStorageAndSampleLimits)
{
   enum pipe_format mixed[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R32G32B32A32_UINT,
   };
   const auto legacy = agx_build_tilebuffer_layout_bounded(
      mixed, 3, 4, false, AGX_G17P_MAX_BYTES_PER_SAMPLE);
   EXPECT_TRUE(legacy.spilled[0]);

   const auto native = agx_build_tilebuffer_layout_with_limits(
      mixed, 3, 4, false, AGX_G17P_MAX_BYTES_PER_SAMPLE, 32768, 2048);
   EXPECT_FALSE(agx_tilebuffer_spills(&native));
   EXPECT_EQ(native.sample_size_B, 32u);
   EXPECT_EQ(native.tile_size, 16u * 16u);
   EXPECT_EQ(native.sample_size_B * native.nr_samples * native.tile_size, 32768u);
   EXPECT_EQ(native._offset_B[2], 0u);
   EXPECT_EQ(native._offset_B[1], 16u);
   EXPECT_EQ(native._offset_B[0], 24u);

   enum pipe_format rgba8[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R8G8B8A8_UNORM,
   };
   for (unsigned samples : {1u, 2u, 4u}) {
      const auto tib = agx_build_tilebuffer_layout_with_limits(
         rgba8, 1, samples, false, AGX_G17P_MAX_BYTES_PER_SAMPLE, 32768, 2048);
      EXPECT_EQ(tib.tile_size, samples == 4 ? 32u * 16u : 32u * 32u);
      EXPECT_LE(tib.nr_samples * tib.tile_size, 2048u);
   }

   /* Limits must survive attachmentless rendering's deferred sample count. */
   auto deferred = agx_build_tilebuffer_layout_with_limits(
      mixed, 3, 0, false, AGX_G17P_MAX_BYTES_PER_SAMPLE, 32768, 2048);
   agx_tilebuffer_set_samples(&deferred, 4);
   EXPECT_EQ(deferred.max_bytes_per_tile, 32768u);
   EXPECT_EQ(deferred.max_samples_per_tile, 2048u);
   EXPECT_EQ(deferred.tile_size, native.tile_size);
   EXPECT_EQ(deferred.sample_size_B, native.sample_size_B);
   EXPECT_FALSE(agx_tilebuffer_spills(&deferred));

   /* Attachmentless variableMultisampleRate resets sample count mid-pass while
    * preserving tilebuffer limits and native-imageblock mode. */
   enum pipe_format empty[AGX_MAX_RENDER_TARGETS] = {PIPE_FORMAT_NONE};
   auto attless = agx_build_tilebuffer_layout_with_limits(
      empty, 0, 0, false, AGX_G17P_MAX_BYTES_PER_SAMPLE, 32768, 2048);
   agx_tilebuffer_set_samples(&attless, 1);
   EXPECT_EQ(attless.nr_samples, 1u);
   EXPECT_EQ(attless.sample_size_B, 0u);
   EXPECT_EQ(attless.tile_size, 32u * 32u);
   for (unsigned next_samples : {4u, 2u, 1u, 4u}) {
      agx_tilebuffer_reset_samples(&attless, next_samples);
      EXPECT_EQ(attless.nr_samples, next_samples);
      EXPECT_EQ(attless.sample_size_B, next_samples > 1 ? 8u : 0u);
      EXPECT_EQ(attless.max_bytes_per_tile, 32768u);
      EXPECT_EQ(attless.max_samples_per_tile, 2048u);
      EXPECT_LE(attless.nr_samples * attless.tile_size, 2048u);
   }
   auto native_attless = agx_build_tilebuffer_layout_for_imageblock(
      empty, 0, 0, false, AGX_G17P_MAX_BYTES_PER_SAMPLE, 32768, 2048);
   agx_tilebuffer_set_samples(&native_attless, 1);
   for (unsigned next_samples : {4u, 2u, 1u}) {
      agx_tilebuffer_reset_samples(&native_attless, next_samples);
      EXPECT_TRUE(native_attless.native_imageblock);
      EXPECT_EQ(native_attless.nr_samples, next_samples);
      EXPECT_EQ(native_attless.sample_size_B, next_samples > 1 ? 8u : 0u);
      EXPECT_LE(native_attless.nr_samples * native_attless.tile_size, 2048u);
   }

   /* True over-capacity layouts still spill. */
   enum pipe_format wide[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R32G32B32A32_UINT,
      PIPE_FORMAT_R32G32B32A32_UINT,
      PIPE_FORMAT_R32G32B32A32_UINT,
   };
   const auto spilling = agx_build_tilebuffer_layout_with_limits(
      wide, 3, 4, false, AGX_G17P_MAX_BYTES_PER_SAMPLE, 32768, 2048);
   EXPECT_TRUE(spilling.spilled[2]);
   EXPECT_FALSE(spilling.spilled[0]);
   EXPECT_FALSE(spilling.spilled[1]);
}

/* hk_tilebuffer_layout() builds a layout with the 48 KiB budget when the
 * kernel reports DRM_ASAHI_FEATURE_TILE_BUFFER_48K, and keeps it whenever it
 * spills nothing and grows the tile size over 32 KiB. These are the layouts it
 * chooses between.
 */
TEST(Tilebuffer, NativeTileBuffer48KLayouts)
{
   const auto build = [](const enum pipe_format *formats, unsigned count,
                         unsigned samples, uint32_t budget) {
      return agx_build_tilebuffer_layout_with_limits_resident(
         formats, count, samples, false, AGX_G17P_MAX_BYTES_PER_SAMPLE, budget,
         2048, 0);
   };

   /* 1x deferred G-buffer passes (40 B/px and 48 B/px): 32 KiB forces 32x16,
    * while 48 KiB keeps 32x32 with every target resident. */
   enum pipe_format gbuf_1x_40[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R8G8B8A8_UNORM,     PIPE_FORMAT_R8G8B8A8_UNORM,
   };
   {
      const auto narrow =
         build(gbuf_1x_40, 6, 1, AGX_NATIVE_TILE_BUFFER_BYTES);
      const auto wide =
         build(gbuf_1x_40, 6, 1, AGX_NATIVE_TILE_BUFFER_48K_BYTES);
      EXPECT_FALSE(agx_tilebuffer_spills(&narrow));
      EXPECT_FALSE(agx_tilebuffer_spills(&wide));
      EXPECT_EQ(narrow.sample_size_B, 40u);
      EXPECT_EQ(narrow.tile_size, 32u * 16u);
      EXPECT_EQ(wide.sample_size_B, 40u);
      EXPECT_EQ(wide.tile_size, 32u * 32u);
      EXPECT_EQ(wide.sample_size_B * wide.nr_samples * wide.tile_size, 40960u);
      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&wide));
   }

   enum pipe_format gbuf_1x_48[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT,
   };
   {
      const auto narrow =
         build(gbuf_1x_48, 6, 1, AGX_NATIVE_TILE_BUFFER_BYTES);
      const auto wide =
         build(gbuf_1x_48, 6, 1, AGX_NATIVE_TILE_BUFFER_48K_BYTES);
      EXPECT_FALSE(agx_tilebuffer_spills(&narrow));
      EXPECT_FALSE(agx_tilebuffer_spills(&wide));
      EXPECT_EQ(narrow.sample_size_B, 48u);
      EXPECT_EQ(narrow.tile_size, 32u * 16u);
      EXPECT_EQ(wide.sample_size_B, 48u);
      EXPECT_EQ(wide.tile_size, 32u * 32u);
      EXPECT_EQ(wide.sample_size_B * wide.nr_samples * wide.tile_size,
                AGX_NATIVE_TILE_BUFFER_48K_BYTES);
      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&wide));
   }

   /* A deferred G-buffer pass and its lighting target: 24-byte samples.
    * 2x grows 32x16 -> 32x32, and 4x grows 16x16 -> 32x16. */
   enum pipe_format gbuffer[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R32_FLOAT,
      PIPE_FORMAT_R8G8B8A8_UNORM,
   };
   for (unsigned count : {4u, 5u}) {
      const auto narrow_2x =
         build(gbuffer, count, 2, AGX_NATIVE_TILE_BUFFER_BYTES);
      const auto wide_2x =
         build(gbuffer, count, 2, AGX_NATIVE_TILE_BUFFER_48K_BYTES);
      EXPECT_FALSE(agx_tilebuffer_spills(&narrow_2x));
      EXPECT_FALSE(agx_tilebuffer_spills(&wide_2x));
      EXPECT_EQ(narrow_2x.tile_size, 32u * 16u);
      EXPECT_EQ(wide_2x.tile_size, 32u * 32u);
      EXPECT_EQ(wide_2x.sample_size_B * wide_2x.nr_samples * wide_2x.tile_size,
                AGX_NATIVE_TILE_BUFFER_48K_BYTES);
      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&wide_2x));

      const auto narrow =
         build(gbuffer, count, 4, AGX_NATIVE_TILE_BUFFER_BYTES);
      EXPECT_FALSE(agx_tilebuffer_spills(&narrow));
      EXPECT_EQ(narrow.sample_size_B, 24u);
      EXPECT_EQ(narrow.tile_size, 16u * 16u);

      const auto wide =
         build(gbuffer, count, 4, AGX_NATIVE_TILE_BUFFER_48K_BYTES);
      EXPECT_FALSE(agx_tilebuffer_spills(&wide));
      EXPECT_EQ(wide.nr_samples, 4u);
      EXPECT_EQ(wide.sample_size_B, 24u);
      EXPECT_EQ(wide.tile_size, 32u * 16u);
      EXPECT_EQ(wide.sample_size_B * wide.nr_samples * wide.tile_size,
                AGX_NATIVE_TILE_BUFFER_48K_BYTES);
      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&wide));
   }

   /* Eight 2x RGBA32 targets spill under either budget, so they keep the
    * 32 KiB layout: with 48 KiB six would stay resident, and the native
    * background and end-of-tile programs take four raw 32-bit targets.
    */
   enum pipe_format rgba32[AGX_MAX_RENDER_TARGETS];
   for (unsigned i = 0; i < AGX_MAX_RENDER_TARGETS; ++i)
      rgba32[i] = PIPE_FORMAT_R32G32B32A32_FLOAT;

   const auto narrow =
      build(rgba32, AGX_MAX_RENDER_TARGETS, 2, AGX_NATIVE_TILE_BUFFER_BYTES);
   const auto wide =
      build(rgba32, AGX_MAX_RENDER_TARGETS, 2, AGX_NATIVE_TILE_BUFFER_48K_BYTES);
   EXPECT_TRUE(agx_tilebuffer_spills(&narrow));
   EXPECT_TRUE(agx_tilebuffer_spills(&wide));

   unsigned narrow_resident = 0, wide_resident = 0;
   for (unsigned i = 0; i < AGX_MAX_RENDER_TARGETS; ++i) {
      narrow_resident += !narrow.spilled[i];
      wide_resident += !wide.spilled[i];
   }
   EXPECT_EQ(narrow_resident, 4u);
   EXPECT_EQ(wide_resident, 6u);
}

TEST(Tilebuffer, ResidentAttachmentsStayInTheTilebuffer)
{
   /* M5 at 4x: 64 bytes per sample. Four RGBA32F targets fill it, so the
    * plain descending-alignment order spills the RGBA8 target. */
   enum pipe_format formats[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R8G8B8A8_UNORM,     PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   const auto plain = agx_build_tilebuffer_layout_resident(
      formats, 5, 4, false, AGX_MAX_RENDER_TARGETS * 16, 65536, 2048, 0);
   EXPECT_TRUE(plain.spilled[0]);
   EXPECT_EQ(plain.resident_mask, 0u);

   /* Asking for RT0 to stay resident moves it first; a filler spills. */
   const auto resident = agx_build_tilebuffer_layout_resident(
      formats, 5, 4, false, AGX_MAX_RENDER_TARGETS * 16, 65536, 2048, 0x1);
   EXPECT_FALSE(resident.spilled[0]);
   EXPECT_EQ(resident._offset_B[0], 0u);
   EXPECT_EQ(resident._offset_B[1], 4u);
   EXPECT_TRUE(resident.spilled[4]);
   EXPECT_EQ(resident.resident_mask, 0x1u);

   /* Rebuilding with the recorded mask reproduces the layout. */
   const auto again = agx_build_tilebuffer_layout_resident(
      formats, 5, 4, false, AGX_MAX_RENDER_TARGETS * 16, 65536, 2048,
      resident.resident_mask);
   EXPECT_EQ(memcmp(&again, &resident, sizeof(again)), 0);

   /* A mask is ignored when the plain order keeps those targets resident. */
   const auto fits = agx_build_tilebuffer_layout_resident(
      formats, 2, 4, false, AGX_MAX_RENDER_TARGETS * 16, 65536, 2048, 0x1);
   EXPECT_FALSE(agx_tilebuffer_spills(&fits));
   EXPECT_EQ(fits.resident_mask, 0u);
   EXPECT_EQ(fits._offset_B[1], 0u);
   EXPECT_EQ(fits._offset_B[0], 16u);
}

TEST(Tilebuffer, G17PCompressedTwoSampleTargetsStayResident)
{
   /* G17P at 2x: a 32 KiB tile of 16x16 pixels holds 64 bytes a sample.
    * Four RGBA32F targets fill it; the descending-alignment order places
    * them first and spills the two (compressed) RGBA16F targets, which G17P
    * cannot do. */
   enum pipe_format formats[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT,
   };
   const auto plain = agx_build_tilebuffer_layout_with_limits_resident(
      formats, 6, 2, false, AGX_G17P_MAX_BYTES_PER_SAMPLE, 32768, 2048, 0);
   EXPECT_TRUE(plain.spilled[0] && plain.spilled[5]);
   EXPECT_FALSE(plain.spilled[4]);
   const auto limits = agx_build_tilebuffer_layout_with_limits(
      formats, 6, 2, false, AGX_G17P_MAX_BYTES_PER_SAMPLE, 32768, 2048);
   EXPECT_EQ(memcmp(&plain, &limits, sizeof(plain)), 0);

   /* Allocated first they stay, and a 16-byte target spills instead. */
   const auto resident = agx_build_tilebuffer_layout_with_limits_resident(
      formats, 6, 2, false, AGX_G17P_MAX_BYTES_PER_SAMPLE, 32768, 2048, 0x21);
   EXPECT_FALSE(resident.spilled[0] || resident.spilled[5]);
   EXPECT_TRUE(resident.spilled[4]);
   EXPECT_EQ(resident.resident_mask, 0x21u);
   EXPECT_EQ(resident.sample_size_B, 64u);

   /* Eight eight-byte targets, the most a 2x pass can compress, fit. */
   enum pipe_format rgba16f[AGX_MAX_RENDER_TARGETS];
   for (unsigned rt = 0; rt < AGX_MAX_RENDER_TARGETS; ++rt)
      rgba16f[rt] = PIPE_FORMAT_R16G16B16A16_FLOAT;
   const auto eight = agx_build_tilebuffer_layout_with_limits_resident(
      rgba16f, 8, 2, false, AGX_G17P_MAX_BYTES_PER_SAMPLE, 32768, 2048, 0xff);
   EXPECT_FALSE(agx_tilebuffer_spills(&eight));

   /* Multiview's eight-byte budget still spills the second one. */
   const auto multiview = agx_build_tilebuffer_layout_with_limits_resident(
      formats, 6, 2, false, AGX_G17P_MAX_UNCOVERED_TILE_BYTES_PER_SAMPLE,
      32768, 2048, 0x21);
   EXPECT_FALSE(multiview.spilled[0]);
   EXPECT_TRUE(multiview.spilled[5]);
}

TEST(Tilebuffer, M5CompressedFourSampleInputAttachmentStaysResident)
{
   /* M5 at 4x: a 64 KiB tile holds 64 bytes per sample. Seven RGBA32F
    * uncompressed attachments (112 B/sample) plus a compressed RGBA16F MSAA4
    * input attachment on RT7 exceed the tilebuffer; plain descending-alignment
    * order spills RT7. Pinning RT7 via resident_mask keeps it resident and
    * spills wider uncompressed RGBA32F targets instead. */
   enum pipe_format formats[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT,
   };
   const auto plain = agx_build_tilebuffer_layout_resident(
      formats, 8, 4, false, AGX_MAX_RENDER_TARGETS * 16, 65536, 2048, 0);
   EXPECT_TRUE(plain.spilled[7]);
   EXPECT_FALSE(plain.spilled[0]);
   EXPECT_FALSE(plain.spilled[3]);
   EXPECT_TRUE(plain.spilled[4]);

   const auto resident = agx_build_tilebuffer_layout_resident(
      formats, 8, 4, false, AGX_MAX_RENDER_TARGETS * 16, 65536, 2048,
      BITFIELD_BIT(7));
   EXPECT_FALSE(resident.spilled[7]);
   EXPECT_EQ(resident._offset_B[7], 0u);
   EXPECT_FALSE(resident.spilled[0]);
   EXPECT_FALSE(resident.spilled[1]);
   EXPECT_FALSE(resident.spilled[2]);
   EXPECT_TRUE(resident.spilled[3]);
   EXPECT_TRUE(resident.spilled[4]);
   EXPECT_TRUE(resident.spilled[5]);
   EXPECT_TRUE(resident.spilled[6]);
   EXPECT_EQ(resident.resident_mask, BITFIELD_BIT(7));
   EXPECT_EQ(resident.sample_size_B, 56u);

   /* All eight 8-byte compressed MSAA4 targets fit without spilling. */
   enum pipe_format rgba16f[AGX_MAX_RENDER_TARGETS];
   for (unsigned rt = 0; rt < AGX_MAX_RENDER_TARGETS; ++rt)
      rgba16f[rt] = PIPE_FORMAT_R16G16B16A16_FLOAT;
   const auto eight = agx_build_tilebuffer_layout_resident(
      rgba16f, 8, 4, false, AGX_MAX_RENDER_TARGETS * 16, 65536, 2048, 0xff);
   EXPECT_FALSE(agx_tilebuffer_spills(&eight));
   EXPECT_EQ(eight.sample_size_B, 64u);
}

class SampleDepthOrder : public ::testing::Test {
 protected:
   SampleDepthOrder()
   {
      glsl_type_singleton_init_or_ref();
   }
   ~SampleDepthOrder()
   {
      glsl_type_singleton_decref();
   }
};
static std::vector<char>
zs_tile_order(unsigned samples, bool overlap, bool stencil)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "sample depth order");
   for (unsigned i = 0; i < samples; ++i) {
      nir_def *mask = nir_imm_intN_t(&b, 1u << (overlap ? 0 : i), 16);
      nir_sample_mask_agx(&b, mask, nir_imm_intN_t(&b, 0, 16));
      auto *zs =
         nir_store_zs_agx(&b, mask, nir_imm_float(&b, float(i) / samples),
                          nir_imm_intN_t(&b, i, 16));
      nir_intrinsic_set_base(zs, stencil ? 2 : 1);
      auto *tile = nir_store_local_pixel_agx(&b, nir_imm_int(&b, i), mask,
                                             nir_undef(&b, 2, 16));
      nir_intrinsic_set_base(tile, 0);
      nir_intrinsic_set_write_mask(tile, 1);
      nir_intrinsic_set_format(tile, PIPE_FORMAT_R32_UINT);
   }
   agx_nir_hoist_g17p_zs_writes(b.shader);
   nir_validate_shader(b.shader, "sample depth ordering");
   std::vector<char> order;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         switch (nir_instr_as_intrinsic(instr)->intrinsic) {
         case nir_intrinsic_sample_mask_agx:
            order.push_back('K');
            break;
         case nir_intrinsic_store_zs_agx:
            order.push_back('Z');
            break;
         case nir_intrinsic_store_local_pixel_agx:
            order.push_back('T');
            break;
         default:
            break;
         }
      }
   }
   ralloc_free(b.shader);
   return order;
}

TEST_F(SampleDepthOrder, KeepDisjointDepthWithItsSampleColour)
{
   for (unsigned samples : {2u, 4u}) {
      std::vector<char> expected{'K'};
      for (unsigned i = 0; i < samples; ++i) {
         expected.push_back('Z');
         expected.push_back('T');
      }
      EXPECT_EQ(zs_tile_order(samples, false, false), expected);
   }
}

TEST_F(SampleDepthOrder, OverlappingDepthSamplesKeepExistingHoist)
{
   EXPECT_EQ(zs_tile_order(2, true, false),
             (std::vector<char>{'K', 'Z', 'Z', 'T', 'T'}));
}

TEST_F(SampleDepthOrder, StencilSamplesKeepExistingHoist)
{
   EXPECT_EQ(zs_tile_order(2, false, true),
             (std::vector<char>{'K', 'Z', 'Z', 'T', 'T'}));
}

static struct agx_tilebuffer_layout
g17p_single_sample_layout(const enum pipe_format *formats, unsigned count,
                          bool layered)
{
   return agx_build_tilebuffer_layout_with_limits(
      formats, count, 1, layered, AGX_G17P_MAX_BYTES_PER_SAMPLE, 32768, 2048);
}

/* At single-sample (1x), every renderable format takes at most 16 bytes of a
 * sample and every compressed G17P colour format at most 8, so eight targets
 * need at most 7 * 16 + 8 = 120 bytes, the G17P per-sample limit, and never
 * spill. Check the 1x bound and every placement. (At 2x/4x MSAA, wide MRT
 * framebuffers can exceed the tilebuffer byte budget and spill; Gallium
 * pre-decompresses those targets via agx_decompress() in
 * agx_set_framebuffer_state() instead of using in-place decompression.)
 */
TEST(Tilebuffer, G17PCompressedColourNeverSpills)
{
   for (unsigned f = 1; f < PIPE_FORMAT_COUNT; ++f) {
      const enum pipe_format format = (enum pipe_format)f;
      if (ail_pixel_format[format].renderable == PIPE_FORMAT_NONE ||
          util_format_is_depth_or_stencil(format))
         continue;

      enum pipe_format one[AGX_MAX_RENDER_TARGETS] = {format};
      const auto tib = g17p_single_sample_layout(one, 1, false);
      EXPECT_FALSE(tib.spilled[0]) << util_format_name(format);
      EXPECT_LE(tib.sample_size_B, 16u) << util_format_name(format);
   }

   static const enum pipe_format widest[] = {
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_UINT,
      PIPE_FORMAT_R32G32B32A32_SINT,
   };

   unsigned admitted = 0;
   for (unsigned f = 1; f < PIPE_FORMAT_COUNT; ++f) {
      const enum pipe_format format = (enum pipe_format)f;
      if (!agx_g17p_compression_color_format(format))
         continue;

      ++admitted;
      const char *name = util_format_name(format);
      EXPECT_NE(ail_pixel_format[format].renderable, PIPE_FORMAT_NONE) << name;
      EXPECT_FALSE(util_format_is_depth_or_stencil(format)) << name;
      EXPECT_LE(util_format_get_blocksize(format), 8u) << name;
      EXPECT_TRUE(ail_can_compress(format, 16, 16, 1)) << name;
      EXPECT_FALSE(ail_can_compress(format, 15, 16, 1)) << name;

      /* The end-of-tile store class is the image's own class (R11G11B10_FLOAT
       * uses its own PBE class on both Gen9 and Gen10 in Gallium). */
      const enum pipe_format eot_pbe =
         format == PIPE_FORMAT_R11G11B10_FLOAT
            ? format
            : agx_g17p_rt0_pbe_format(util_format_linear(format));
      EXPECT_TRUE(ail_formats_compatible(format, eot_pbe)) << name;

      enum pipe_format one[AGX_MAX_RENDER_TARGETS] = {format};
      EXPECT_LE(g17p_single_sample_layout(one, 1, false).sample_size_B, 8u)
         << name;

      for (enum pipe_format wide : widest) {
         for (unsigned slot = 0; slot < AGX_MAX_RENDER_TARGETS; ++slot) {
            enum pipe_format formats[AGX_MAX_RENDER_TARGETS];
            for (unsigned rt = 0; rt < AGX_MAX_RENDER_TARGETS; ++rt)
               formats[rt] = rt == slot ? format : wide;

            for (bool layered : {false, true}) {
               const auto tib = g17p_single_sample_layout(
                  formats, AGX_MAX_RENDER_TARGETS, layered);
               EXPECT_FALSE(tib.spilled[slot])
                  << name << " in slot " << slot << " next to "
                  << util_format_name(wide);
            }
         }
      }
   }

   /* Honeykrisp's 46 Vulkan formats are 41 pipe formats (the five
    * A8B8G8R8 PACK32 formats are R8G8B8A8); Gallium adds 12 X variants plus
    * R11G11B10_FLOAT. */
   EXPECT_EQ(admitted, 54u);
   EXPECT_TRUE(agx_g17p_compression_color_format(PIPE_FORMAT_R11G11B10_FLOAT));

   /* An X variant is its A variant's channel class, type and tilebuffer
    * format, so it compresses identically. */
   static const enum pipe_format x_variants[][2] = {
      {PIPE_FORMAT_R8G8B8X8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM},
      {PIPE_FORMAT_R8G8B8X8_SNORM, PIPE_FORMAT_R8G8B8A8_SNORM},
      {PIPE_FORMAT_R8G8B8X8_UINT, PIPE_FORMAT_R8G8B8A8_UINT},
      {PIPE_FORMAT_R8G8B8X8_SINT, PIPE_FORMAT_R8G8B8A8_SINT},
      {PIPE_FORMAT_R8G8B8X8_SRGB, PIPE_FORMAT_R8G8B8A8_SRGB},
      {PIPE_FORMAT_B8G8R8X8_UNORM, PIPE_FORMAT_B8G8R8A8_UNORM},
      {PIPE_FORMAT_B8G8R8X8_SRGB, PIPE_FORMAT_B8G8R8A8_SRGB},
      {PIPE_FORMAT_R10G10B10X2_UNORM, PIPE_FORMAT_R10G10B10A2_UNORM},
      {PIPE_FORMAT_B10G10R10X2_UNORM, PIPE_FORMAT_B10G10R10A2_UNORM},
      {PIPE_FORMAT_R16G16B16X16_UINT, PIPE_FORMAT_R16G16B16A16_UINT},
      {PIPE_FORMAT_R16G16B16X16_SINT, PIPE_FORMAT_R16G16B16A16_SINT},
      {PIPE_FORMAT_R16G16B16X16_FLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT},
   };
   for (const auto &pair : x_variants) {
      const char *name = util_format_name(pair[0]);
      EXPECT_TRUE(agx_g17p_compression_color_format(pair[0])) << name;
      EXPECT_TRUE(agx_g17p_compression_color_format(pair[1])) << name;
      EXPECT_EQ(ail_pixel_format[pair[0]].channels,
                ail_pixel_format[pair[1]].channels) << name;
      EXPECT_EQ(ail_pixel_format[pair[0]].type,
                ail_pixel_format[pair[1]].type) << name;
      EXPECT_EQ(ail_pixel_format[pair[0]].renderable,
                ail_pixel_format[pair[1]].renderable) << name;
      EXPECT_EQ(util_format_get_blocksize(pair[0]),
                util_format_get_blocksize(pair[1])) << name;
   }

   /* No shared-exponent, 16-byte, depth or stencil format. */
   static const enum pipe_format refused[] = {
      PIPE_FORMAT_R9G9B9E5_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R32G32B32A32_UINT,
      PIPE_FORMAT_Z32_FLOAT, PIPE_FORMAT_Z16_UNORM, PIPE_FORMAT_S8_UINT,
      PIPE_FORMAT_R4G4B4A4_UNORM, PIPE_FORMAT_B5G5R5A1_UNORM,
      PIPE_FORMAT_A8_UNORM, PIPE_FORMAT_L8_UNORM,
   };
   for (enum pipe_format format : refused)
      EXPECT_FALSE(agx_g17p_compression_color_format(format))
         << util_format_name(format);

   /* 16-byte RGBA32 colour formats live in their own helper so wide-MRT spill
    * invariants on the <=8-byte set stay explicit. */
   unsigned admitted_16b = 0;
   for (unsigned f = 1; f < PIPE_FORMAT_COUNT; ++f) {
      const enum pipe_format format = (enum pipe_format)f;
      if (!agx_g17p_compression_color_format_16b(format))
         continue;

      ++admitted_16b;
      const char *name = util_format_name(format);
      EXPECT_FALSE(agx_g17p_compression_color_format(format)) << name;
      EXPECT_NE(ail_pixel_format[format].renderable, PIPE_FORMAT_NONE) << name;
      EXPECT_FALSE(util_format_is_depth_or_stencil(format)) << name;
      EXPECT_EQ(util_format_get_blocksize(format), 16u) << name;
      EXPECT_TRUE(ail_can_compress(format, 16, 16, 1)) << name;
      EXPECT_FALSE(ail_can_compress(format, 15, 16, 1)) << name;
      EXPECT_TRUE(ail_formats_compatible(
         format, agx_g17p_rt0_pbe_format(util_format_linear(format))))
         << name;

      enum pipe_format one[AGX_MAX_RENDER_TARGETS] = {format};
      const auto tib1 = g17p_single_sample_layout(one, 1, false);
      EXPECT_FALSE(tib1.spilled[0]) << name;
      EXPECT_EQ(tib1.sample_size_B, 16u) << name;

      /* Eight 16-byte targets exceed G17P's 120-byte budget and spill the
       * eighth target, which agx_set_framebuffer_state() pre-decompresses. */
      enum pipe_format eight[AGX_MAX_RENDER_TARGETS];
      for (unsigned rt = 0; rt < AGX_MAX_RENDER_TARGETS; ++rt)
         eight[rt] = format;
      const auto tib8 =
         g17p_single_sample_layout(eight, AGX_MAX_RENDER_TARGETS, false);
      EXPECT_TRUE(agx_tilebuffer_spills(&tib8)) << name;
      EXPECT_TRUE(tib8.spilled[AGX_MAX_RENDER_TARGETS - 1]) << name;
   }
   EXPECT_EQ(admitted_16b, 6u);

   static const enum pipe_format x_variants_16b[][2] = {
      {PIPE_FORMAT_R32G32B32X32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT},
      {PIPE_FORMAT_R32G32B32X32_UINT, PIPE_FORMAT_R32G32B32A32_UINT},
      {PIPE_FORMAT_R32G32B32X32_SINT, PIPE_FORMAT_R32G32B32A32_SINT},
   };
   for (const auto &pair : x_variants_16b) {
      const char *name = util_format_name(pair[0]);
      EXPECT_TRUE(agx_g17p_compression_color_format_16b(pair[0])) << name;
      EXPECT_TRUE(agx_g17p_compression_color_format_16b(pair[1])) << name;
      EXPECT_EQ(ail_pixel_format[pair[0]].channels,
                ail_pixel_format[pair[1]].channels) << name;
      EXPECT_EQ(ail_pixel_format[pair[0]].type,
                ail_pixel_format[pair[1]].type) << name;
      EXPECT_EQ(ail_pixel_format[pair[0]].renderable,
                ail_pixel_format[pair[1]].renderable) << name;
   }
}

TEST(Tilebuffer, PackFirstIfFitsMovesClearedRTIntoFirst8Bytes)
{
   /* Default descending-alignment order puts 16B RGBA32F at [0, 16) and
    * 4B RGBA8 at [16, 20). Packing RT1 first moves it into [0, 4) without
    * changing sample_size_B, tile_size, or spilling. */
   enum pipe_format formats[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R8G8B8A8_UNORM,
   };
   auto tib = agx_build_tilebuffer_layout_with_limits(
      formats, 2, 4, false, AGX_G17P_MAX_BYTES_PER_SAMPLE, 32768, 2048);
   EXPECT_EQ(agx_tilebuffer_offset_B(&tib, 0), 0u);
   EXPECT_EQ(agx_tilebuffer_offset_B(&tib, 1), 16u);
   EXPECT_EQ(agx_tilebuffer_format_size_B(PIPE_FORMAT_R32G32B32A32_FLOAT), 16u);
   EXPECT_EQ(agx_tilebuffer_format_size_B(PIPE_FORMAT_R8G8B8A8_UNORM), 4u);

   const uint16_t orig_tile = tib.tile_size;
   EXPECT_TRUE(agx_tilebuffer_pack_first_if_fits(&tib, BITFIELD_BIT(1), 8));
   EXPECT_EQ(tib.first_mask, BITFIELD_BIT(1));
   EXPECT_EQ(agx_tilebuffer_offset_B(&tib, 1), 0u);
   EXPECT_EQ(agx_tilebuffer_offset_B(&tib, 0), 4u);
   EXPECT_EQ(tib.tile_size, orig_tile);
   EXPECT_FALSE(agx_tilebuffer_spills(&tib));

   /* Rebuilding + applying first_mask reproduces the layout byte-for-byte. */
   auto rebuilt = agx_build_tilebuffer_layout_with_limits(
      formats, 2, 4, false, AGX_G17P_MAX_BYTES_PER_SAMPLE, 32768, 2048);
   agx_tilebuffer_apply_first_mask(&rebuilt, tib.first_mask);
   EXPECT_EQ(memcmp(&rebuilt, &tib, sizeof(tib)), 0);

   /* Already within [0, 8): no-op and first_mask stays 0. */
   enum pipe_format fits_formats[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R8G8B8A8_UNORM,
   };
   auto already = agx_build_tilebuffer_layout_with_limits(
      fits_formats, 2, 4, false, AGX_G17P_MAX_BYTES_PER_SAMPLE, 32768, 2048);
   EXPECT_FALSE(agx_tilebuffer_pack_first_if_fits(&already, BITFIELD_BIT(0), 8));
   EXPECT_EQ(already.first_mask, 0u);

   /* Moving RT1 (4B) ahead of RT0 (8B) fits RT1 into [0, 4). */
   EXPECT_TRUE(agx_tilebuffer_pack_first_if_fits(&already, BITFIELD_BIT(1), 8));
   EXPECT_EQ(already.first_mask, BITFIELD_BIT(1));
   EXPECT_EQ(agx_tilebuffer_offset_B(&already, 1), 0u);
   EXPECT_EQ(agx_tilebuffer_offset_B(&already, 0), 4u);

   /* Combined cleared size > 8B: refused and layout stays untouched. */
   auto wide = agx_build_tilebuffer_layout_with_limits(
      fits_formats, 2, 4, false, AGX_G17P_MAX_BYTES_PER_SAMPLE, 32768, 2048);
   const auto wide_orig = wide;
   EXPECT_FALSE(agx_tilebuffer_pack_first_if_fits(
      &wide, BITFIELD_BIT(0) | BITFIELD_BIT(1), 8));
   EXPECT_EQ(memcmp(&wide, &wide_orig, sizeof(wide)), 0);

   /* Deferred MSAA4 tile pass: 3 transient G-buffer targets (DONT_CARE) plus
    * 1 stored RGBA8 lighting output at RT3. Packing only the stored RT3 puts
    * it at offset 0 within the 8B uncovered-tile limit without spilling. */
   enum pipe_format deferred_formats[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_R8G8B8A8_UNORM,
   };
   auto def = agx_build_tilebuffer_layout_with_limits(
      deferred_formats, 4, 4, false, AGX_G17P_MAX_BYTES_PER_SAMPLE, 32768,
      2048);
   EXPECT_GT(def.sample_size_B, 8u);
   EXPECT_GT(agx_tilebuffer_offset_B(&def, 3), 8u);
   EXPECT_TRUE(agx_tilebuffer_pack_first_if_fits(&def, BITFIELD_BIT(3), 8));
   EXPECT_EQ(agx_tilebuffer_offset_B(&def, 3), 0u);
   EXPECT_FALSE(agx_tilebuffer_spills(&def));
}

/* Interchange is advertised exactly where the shared Gen9 2D compression
 * capability is enabled, and for the eight plain 32-bit 8-bit and 10-bit
 * RGB/RGBA formats. Every other chip and format (including FP16 and 10-bit
 * UINT) keeps the modifier list it had before. */
TEST(Interchange, ModifierSupport)
{
   static const uint64_t all_modifiers[] = {
      DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED,
      DRM_FORMAT_MOD_APPLE_GPU_TILED,
      DRM_FORMAT_MOD_APPLE_INTERCHANGE,
      DRM_FORMAT_MOD_LINEAR,
   };
   const std::vector<uint64_t> base_list = {
      DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED,
      DRM_FORMAT_MOD_APPLE_GPU_TILED,
      DRM_FORMAT_MOD_LINEAR,
   };
   const std::vector<uint64_t> interchange_list = {
      DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED,
      DRM_FORMAT_MOD_APPLE_GPU_TILED,
      DRM_FORMAT_MOD_APPLE_INTERCHANGE,
      DRM_FORMAT_MOD_LINEAR,
   };

   /* Explicit sanity checks: AGX2 (M1/M2) and unmeasured Gen9 parts (G15P)
    * refuse Interchange; G15G, G15S, G15C, G16G, G17P, M5 Gen10
    * (G17G/G17S/G17C/G17D), and G18G (M6) admit it. */
   EXPECT_FALSE(agx_chip_supports_interchange(AGX_CHIP_G13G));
   EXPECT_FALSE(agx_chip_supports_interchange(AGX_CHIP_G14G));
   EXPECT_FALSE(agx_chip_supports_interchange(AGX_CHIP_G15P));
   EXPECT_TRUE(agx_chip_supports_interchange(AGX_CHIP_G15G));
   EXPECT_TRUE(agx_chip_supports_interchange(AGX_CHIP_G15S));
   EXPECT_TRUE(agx_chip_supports_interchange(AGX_CHIP_G15C));
   EXPECT_TRUE(agx_chip_supports_interchange(AGX_CHIP_G16G));
   EXPECT_TRUE(agx_chip_supports_interchange(AGX_CHIP_G17P));
   EXPECT_TRUE(agx_chip_supports_interchange(AGX_CHIP_G17G));
   EXPECT_TRUE(agx_chip_supports_interchange(AGX_CHIP_G17S));
   EXPECT_TRUE(agx_chip_supports_interchange(AGX_CHIP_G17C));
   EXPECT_TRUE(agx_chip_supports_interchange(AGX_CHIP_G17D));
   EXPECT_TRUE(agx_chip_supports_interchange(AGX_CHIP_G18G));
   EXPECT_FALSE(agx_chip_supports_interchange(AGX_CHIP_UNKNOWN));

   /* Explicit negative checks for unsupported display/HDR formats. */
   EXPECT_FALSE(agx_interchange_modifier_supported(AGX_CHIP_G17P,
                                                   PIPE_FORMAT_R16G16B16A16_FLOAT));
   EXPECT_FALSE(agx_interchange_modifier_supported(AGX_CHIP_G17P,
                                                   PIPE_FORMAT_R10G10B10A2_UINT));
   EXPECT_FALSE(agx_interchange_modifier_supported(AGX_CHIP_G17P,
                                                   PIPE_FORMAT_B10G10R10A2_UINT));
   EXPECT_FALSE(agx_interchange_modifier_supported(AGX_CHIP_G17P,
                                                   PIPE_FORMAT_R11G11B10_FLOAT));
   EXPECT_FALSE(agx_interchange_modifier_supported(AGX_CHIP_G17P,
                                                   PIPE_FORMAT_B8G8R8A8_SRGB));

   for (unsigned c = 0; c <= AGX_CHIP_UNKNOWN; ++c) {
      const enum agx_chip chip = (enum agx_chip)c;
      const bool capable = agx_chip_gen9_interchange(chip);

      EXPECT_EQ(agx_chip_supports_interchange(chip), capable) << c;

      for (unsigned f = 1; f < PIPE_FORMAT_COUNT; ++f) {
         const enum pipe_format format = (enum pipe_format)f;
         const bool supported = format == PIPE_FORMAT_B8G8R8A8_UNORM ||
                                format == PIPE_FORMAT_B8G8R8X8_UNORM ||
                                format == PIPE_FORMAT_R8G8B8A8_UNORM ||
                                format == PIPE_FORMAT_R8G8B8X8_UNORM ||
                                format == PIPE_FORMAT_B10G10R10A2_UNORM ||
                                format == PIPE_FORMAT_B10G10R10X2_UNORM ||
                                format == PIPE_FORMAT_R10G10B10A2_UNORM ||
                                format == PIPE_FORMAT_R10G10B10X2_UNORM;

         EXPECT_EQ(agx_interchange_modifier_supported(chip, format),
                   capable && supported)
            << c << " " << util_format_name(format);

         for (bool nocompress : {false, true}) {
            std::vector<uint64_t> advertised;
            for (uint64_t mod : all_modifiers) {
               if (agx_dmabuf_modifier_supported(chip, nocompress, mod, format))
                  advertised.push_back(mod);
            }
            EXPECT_EQ(advertised,
                      (capable && supported && !nocompress) ? interchange_list
                                                            : base_list)
               << c << " " << util_format_name(format) << " " << nocompress;
         }
      }
   }
}

TEST(Tilebuffer, G18GNativeMixedEpilogMask)
{
   enum pipe_format rgba8[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_R8G8B8A8_UNORM,
   };
   struct agx_tilebuffer_layout tib =
      agx_build_tilebuffer_layout_resident(rgba8, 3, 1, false, 64, 65536, 2048,
                                           0);
   EXPECT_EQ(agx_g18g_word_mrt_mask(&tib), 0x7u);
   EXPECT_EQ(agx_g18g_native_mixed_mask(&tib), 0u);
   EXPECT_EQ(agx_g18g_native_mixed_epilog_mask(&tib), 0x7u);

   /* sRGB RGBA8 is owned by word MRT but admitted by native mixed epilog. */
   enum pipe_format srgb[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R8G8B8A8_SRGB,
      PIPE_FORMAT_R8G8B8A8_SRGB,
      PIPE_FORMAT_R8G8B8A8_SRGB,
   };
   struct agx_tilebuffer_layout srgb_tib =
      agx_build_tilebuffer_layout_resident(srgb, 3, 1, false, 64, 65536, 2048,
                                           0);
   EXPECT_EQ(agx_g18g_native_mixed_mask(&srgb_tib), 0u);
   EXPECT_EQ(agx_g18g_native_mixed_epilog_mask(&srgb_tib), 0x7u);

   /* Raw32 (RGBA32 / RG32) MRT layouts are owned by raw32 MRT, share the
    * native1130 tile layout, and are admitted by native mixed epilog. */
   enum pipe_format rgba32f[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   struct agx_tilebuffer_layout rgba32f_tib =
      agx_build_tilebuffer_layout_resident(rgba32f, 4, 1, false, 128, 131072,
                                           1024, 0);
   EXPECT_EQ(agx_g18g_raw32_mrt_mask(&rgba32f_tib), 0xfu);
   EXPECT_EQ(agx_g18g_native_mixed_mask(&rgba32f_tib), 0u);
   EXPECT_EQ(agx_g18g_native_mixed_epilog_mask(&rgba32f_tib), 0xfu);
   EXPECT_EQ(agx_g18g_native_mixed_layered_epilog_mask(&rgba32f_tib), 0xfu);

   enum pipe_format rg32f[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R32G32_FLOAT,
      PIPE_FORMAT_R32G32_FLOAT,
   };
   struct agx_tilebuffer_layout rg32f_tib =
      agx_build_tilebuffer_layout_resident(rg32f, 2, 1, false, 128, 131072,
                                           1024, 0);
   EXPECT_EQ(agx_g18g_raw32_mrt_mask(&rg32f_tib), 0x3u);
   EXPECT_EQ(agx_g18g_native_mixed_mask(&rg32f_tib), 0u);
   EXPECT_EQ(agx_g18g_native_mixed_epilog_mask(&rg32f_tib), 0x3u);
   EXPECT_EQ(agx_g18g_native_mixed_layered_epilog_mask(&rg32f_tib), 0x3u);

   /* Non-renderable formats stay excluded. */
   enum pipe_format unsupported[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_R32G32B32_FLOAT,
   };
   struct agx_tilebuffer_layout unsupported_tib =
      agx_build_tilebuffer_layout_resident(unsupported, 2, 1, false, 64, 65536,
                                           2048, 0);
   EXPECT_EQ(agx_g18g_native_mixed_epilog_mask(&unsupported_tib), 0u);

   /* SNORM, 16-bit UNORM/SNORM, narrow sRGB, B10G10R10A2 and swizzled 16-bit
    * packed UNORM formats match both masks and map to their EOT classes. */
   enum pipe_format extra[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R8_SNORM,
      PIPE_FORMAT_R8_SRGB,
      PIPE_FORMAT_R16_UNORM,
      PIPE_FORMAT_R16G16_SNORM,
      PIPE_FORMAT_B10G10R10A2_UNORM,
      PIPE_FORMAT_A4R4G4B4_UNORM,
   };
   struct agx_tilebuffer_layout extra_tib =
      agx_build_tilebuffer_layout_g18_mixed(extra, 6);
   EXPECT_EQ(agx_g18g_native_mixed_mask(&extra_tib), 0x3fu);
   EXPECT_EQ(agx_g18g_native_mixed_epilog_mask(&extra_tib), 0x3fu);
   EXPECT_EQ(agx_g18g_native_mixed_eot_class(PIPE_FORMAT_R8_SNORM), 3);
   EXPECT_EQ(agx_g18g_native_mixed_eot_class(PIPE_FORMAT_R8_SRGB), 3);
   EXPECT_EQ(agx_g18g_native_mixed_eot_class(PIPE_FORMAT_R16_UNORM), 4);
   EXPECT_EQ(agx_g18g_native_mixed_eot_class(PIPE_FORMAT_R16G16_SNORM), 4);
   EXPECT_EQ(agx_g18g_native_mixed_eot_class(PIPE_FORMAT_B10G10R10A2_UNORM), 3);
   EXPECT_EQ(agx_g18g_native_mixed_eot_class(PIPE_FORMAT_A4R4G4B4_UNORM), 1);

   /* Default (Gallium-shared) native-mixed helpers keep layered layouts
    * excluded; Borealis's layered helpers admit 1x layered layouts up to
    * 32 B/sample (32 KiB at 32x32) and exclude >32 B/sample and MSAA. */
   struct agx_tilebuffer_layout layered_tib =
      agx_build_tilebuffer_layout_resident(rgba8, 3, 1, true, 32, 32768, 2048,
                                           0);
   EXPECT_EQ(agx_g18g_native_mixed_mask(&layered_tib), 0u);
   EXPECT_EQ(agx_g18g_native_mixed_epilog_mask(&layered_tib), 0u);
   EXPECT_EQ(agx_g18g_native_mixed_layered_mask(&layered_tib), 0u);
   EXPECT_EQ(agx_g18g_native_mixed_layered_epilog_mask(&layered_tib), 0x7u);

   enum pipe_format layered_uint[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R8G8B8A8_UINT,
      PIPE_FORMAT_R8G8B8A8_UINT,
      PIPE_FORMAT_R8G8B8A8_UINT,
      PIPE_FORMAT_R8G8B8A8_UINT,
   };
   EXPECT_EQ(agx_g18g_native_mixed_tile_bytes(layered_uint, 4, 1, true, false),
             0u);
   EXPECT_EQ(
      agx_g18g_native_mixed_layered_tile_bytes(layered_uint, 4, 1, true, false),
      16u * 32u * 32u);
   struct agx_tilebuffer_layout layered_uint_tib =
      agx_build_tilebuffer_layout_g18_mixed_layered(layered_uint, 4, true);
   EXPECT_TRUE(layered_uint_tib.layered);
   EXPECT_EQ(agx_g18g_native_mixed_mask(&layered_uint_tib), 0u);
   EXPECT_EQ(agx_g18g_native_mixed_epilog_mask(&layered_uint_tib), 0u);
   EXPECT_EQ(agx_g18g_native_mixed_layered_mask(&layered_uint_tib), 0xfu);
   EXPECT_EQ(agx_g18g_native_mixed_layered_epilog_mask(&layered_uint_tib),
             0xfu);

   enum pipe_format layered_wide[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R16G16B16A16_FLOAT,
   };
   EXPECT_EQ(
      agx_g18g_native_mixed_layered_tile_bytes(layered_wide, 5, 1, true, true),
      0u);
   struct agx_tilebuffer_layout layered_wide_tib =
      agx_build_tilebuffer_layout_g18_mixed_layered(layered_wide, 5, true);
   EXPECT_EQ(agx_g18g_native_mixed_layered_mask(&layered_wide_tib), 0u);
   EXPECT_EQ(agx_g18g_native_mixed_layered_epilog_mask(&layered_wide_tib), 0u);
   EXPECT_EQ(agx_g18g_native_mixed_resident_epilog_mask(&layered_wide_tib), 0u);

   /* Layered 1x spilling layouts keep index-ordered resident targets in the
    * 32B layered tile; resident_epilog_mask exposes them while the unspilled
    * masks stay 0. */
   enum pipe_format layered_8x16f[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT,
   };
   struct agx_tilebuffer_layout layered_8x16f_tib =
      agx_build_tilebuffer_layout_resident(layered_8x16f, 8, 1, true, 32, 32768,
                                           2048, 0);
   EXPECT_TRUE(agx_tilebuffer_spills(&layered_8x16f_tib));
   EXPECT_EQ(agx_g18g_native_mixed_layered_mask(&layered_8x16f_tib), 0u);
   EXPECT_EQ(agx_g18g_native_mixed_resident_epilog_mask(&layered_8x16f_tib),
             0xfu);

   enum pipe_format layered_8x32f[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   struct agx_tilebuffer_layout layered_8x32f_tib =
      agx_build_tilebuffer_layout_resident(layered_8x32f, 8, 1, true, 32, 32768,
                                           2048, 0);
   EXPECT_TRUE(agx_tilebuffer_spills(&layered_8x32f_tib));
   EXPECT_EQ(agx_g18g_native_mixed_resident_epilog_mask(&layered_8x32f_tib),
             0x3u);

   struct agx_tilebuffer_layout msaa_tib =
      agx_build_tilebuffer_layout_resident(rgba8, 3, 4, false, 64, 65536, 2048,
                                           0);
   EXPECT_EQ(agx_g18g_native_mixed_epilog_mask(&msaa_tib), 0u);
   EXPECT_EQ(agx_g18g_native_mixed_layered_epilog_mask(&msaa_tib), 0u);

   /* Genuine mixed layouts match both masks. */
   enum pipe_format mixed[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_R16G16B16A16_FLOAT,
   };
   struct agx_tilebuffer_layout mixed_tib =
      agx_build_tilebuffer_layout_g18_mixed(mixed, 2);
   EXPECT_EQ(agx_g18g_native_mixed_mask(&mixed_tib), 0x3u);
   EXPECT_EQ(agx_g18g_native_mixed_epilog_mask(&mixed_tib), 0x3u);

   enum pipe_format mixed_f16[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_R16_FLOAT,
      PIPE_FORMAT_R16G16_FLOAT,
   };
   struct agx_tilebuffer_layout mixed_f16_tib =
      agx_build_tilebuffer_layout_g18_mixed(mixed_f16, 3);
   EXPECT_EQ(agx_g18g_native_mixed_mask(&mixed_f16_tib), 0x7u);
   EXPECT_EQ(agx_g18g_native_mixed_epilog_mask(&mixed_f16_tib), 0x7u);

   /* Wide single-sample mixed layouts whose natural byte end is 88, 104, or
    * 120 pad sample_size_B up to the next 16-byte wide_single step (96, 112,
    * 128) so they remain admitted on the native1130 path without needing new
    * kernel sample sizes (dEQP-VK.renderpasses.*.attachment.8.675). */
   enum pipe_format mixed_88[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R8G8B8A8_SRGB,
      PIPE_FORMAT_R16G16_UINT,
      PIPE_FORMAT_R16G16B16A16_SINT,
      PIPE_FORMAT_R32G32B32A32_SINT,
      PIPE_FORMAT_R32G32_UINT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   EXPECT_EQ(agx_g18g_native_mixed_tile_bytes(mixed_88, 8, 1, false, false),
             96u * 32u * 32u);
   EXPECT_EQ(agx_g18g_native_mixed_layered_tile_bytes(mixed_88, 8, 1, false,
                                                      false),
             96u * 32u * 32u);
   struct agx_tilebuffer_layout mixed_88_tib =
      agx_build_tilebuffer_layout_g18_mixed(mixed_88, 8);
   EXPECT_EQ(mixed_88_tib.sample_size_B, 96u);
   EXPECT_EQ(mixed_88_tib.tile_size, 32u * 32u);
   EXPECT_EQ(agx_g18g_native_mixed_mask(&mixed_88_tib), 0xffu);
   EXPECT_EQ(agx_g18g_native_mixed_epilog_mask(&mixed_88_tib), 0xffu);

   enum pipe_format mixed_104[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   EXPECT_EQ(agx_g18g_native_mixed_tile_bytes(mixed_104, 7, 1, false, false),
             112u * 32u * 32u);
   struct agx_tilebuffer_layout mixed_104_tib =
      agx_build_tilebuffer_layout_g18_mixed(mixed_104, 7);
   EXPECT_EQ(mixed_104_tib.sample_size_B, 112u);
   EXPECT_EQ(agx_g18g_native_mixed_mask(&mixed_104_tib), 0x7fu);

   enum pipe_format mixed_120[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   EXPECT_EQ(agx_g18g_native_mixed_tile_bytes(mixed_120, 8, 1, false, false),
             128u * 32u * 32u);
   struct agx_tilebuffer_layout mixed_120_tib =
      agx_build_tilebuffer_layout_g18_mixed(mixed_120, 8);
   EXPECT_EQ(mixed_120_tib.sample_size_B, 128u);
   EXPECT_EQ(agx_g18g_native_mixed_mask(&mixed_120_tib), 0xffu);
}

static void
verify_tilebuffer_invariants(const struct agx_tilebuffer_layout *tib,
                             unsigned nr_cbufs)
{
   BITSET_DECLARE(occupied, AGX_G17P_MAX_BYTES_PER_SAMPLE) = {0};
   for (unsigned rt = 0; rt < nr_cbufs; ++rt) {
      if (tib->logical_format[rt] == PIPE_FORMAT_NONE || tib->spilled[rt])
         continue;
      const enum pipe_format phys = agx_tilebuffer_physical_format(tib, rt);
      const unsigned align_B = MAX2(util_format_get_blocksize(phys), 1u);
      const unsigned size_B = agx_tilebuffer_format_size_B(tib->logical_format[rt]);
      const unsigned off_B = agx_tilebuffer_offset_B(tib, rt);
      EXPECT_EQ(off_B % align_B, 0u) << "rt " << rt;
      EXPECT_LE(off_B + size_B, tib->sample_size_B) << "rt " << rt;
      EXPECT_FALSE(BITSET_TEST_RANGE(occupied, off_B, off_B + size_B - 1))
         << "overlap at rt " << rt;
      BITSET_SET_RANGE(occupied, off_B, off_B + size_B - 1);
   }
}

TEST(Tilebuffer, SpilledTargetDoesNotLeakAlignmentPadding)
{
   /* Pin RT0 (R8_UNORM, 1B) with first_mask under an 8-byte sample budget.
    * RT1 (RGBA32F, align=4, size=16) spills and must not advance offset_B from
    * 1 to 4; otherwise RT2 (RGBA8, 4B) would be pushed to [4, 8) and RT3
    * (R8G8_UNORM, 2B) would needlessly spill. */
   enum pipe_format formats[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R8_UNORM,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_R8G8_UNORM,
   };
   struct agx_tilebuffer_layout tib = agx_build_tilebuffer_layout_with_limits(
      formats, 4, 2, false, 8, 32768, 2048);
   agx_tilebuffer_apply_first_mask(&tib, BITFIELD_BIT(0));

   verify_tilebuffer_invariants(&tib, 4);
   EXPECT_FALSE(tib.spilled[0]);
   EXPECT_TRUE(tib.spilled[1]);
   EXPECT_FALSE(tib.spilled[2]);
   EXPECT_FALSE(tib.spilled[3]);
   EXPECT_EQ(tib.sample_size_B, 8u);
}

TEST(Tilebuffer, FirstMaskBackfillsAlignmentHole)
{
   /* RT0 (R16_FLOAT, 2B) pinned first at [0, 2); RT1 (R11G11B10_FLOAT, align=4)
    * jumps to [4, 8) opening a 2-byte hole [2, 4). Backfilling RT2 (R16_FLOAT,
    * 2B) into [2, 4) lets RT3 (RGBA16F, 8B) sit at [8, 16) -> sample_size_B=16
    * instead of 24, doubling the 4x MSAA tile size from 16x16 to 32x16 on 32 KiB. */
   enum pipe_format formats[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R16_FLOAT,
      PIPE_FORMAT_R11G11B10_FLOAT,
      PIPE_FORMAT_R16_FLOAT,
      PIPE_FORMAT_R16G16B16A16_FLOAT,
   };
   struct agx_tilebuffer_layout tib = agx_build_tilebuffer_layout_with_limits(
      formats, 4, 4, false, AGX_G17P_MAX_BYTES_PER_SAMPLE, 32768, 2048);
   agx_tilebuffer_apply_first_mask(&tib, BITFIELD_BIT(0));

   verify_tilebuffer_invariants(&tib, 4);
   EXPECT_FALSE(agx_tilebuffer_spills(&tib));
   EXPECT_EQ(agx_tilebuffer_offset_B(&tib, 0), 0u);
   EXPECT_EQ(agx_tilebuffer_offset_B(&tib, 2), 2u);
   EXPECT_EQ(agx_tilebuffer_offset_B(&tib, 1), 4u);
   EXPECT_EQ(agx_tilebuffer_offset_B(&tib, 3), 8u);
   EXPECT_EQ(tib.sample_size_B, 16u);
   EXPECT_EQ(tib.tile_size, 32u * 16u);

   /* 3-byte hole [1, 4) split into align-2 [2, 4) and align-1 [1, 2). */
   enum pipe_format split_hole[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R8_UNORM,
      PIPE_FORMAT_R32_FLOAT,
      PIPE_FORMAT_R16_FLOAT,
      PIPE_FORMAT_R8_UNORM,
   };
   struct agx_tilebuffer_layout tib2 = agx_build_tilebuffer_layout_with_limits(
      split_hole, 4, 1, false, AGX_G17P_MAX_BYTES_PER_SAMPLE, 32768, 2048);
   agx_tilebuffer_apply_first_mask(&tib2, BITFIELD_BIT(0));
   verify_tilebuffer_invariants(&tib2, 4);
   EXPECT_FALSE(agx_tilebuffer_spills(&tib2));
   EXPECT_EQ(tib2.sample_size_B, 8u);
}

TEST(Tilebuffer, SpillingMRTMaximizesResidentBytes)
{
   /* 4x MSAA on 32 KiB (G15/G16/G17P) or 8x MSAA on 64 KiB (M5): 32 B/sample cap.
    * Greedy descending alignment places 16+8+4 = 28 B and spills RGBA16F (8 B).
    * Optimal resident-set packing places 16+8+8 = 32 B and spills only R11G11B10F
    * (4 B), cutting DRAM spill traffic by 50%. */
   enum pipe_format gbuf32[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32_FLOAT,
      PIPE_FORMAT_R11G11B10_FLOAT,
      PIPE_FORMAT_R16G16B16A16_FLOAT,
   };
   const auto tib32 = agx_build_tilebuffer_layout_with_limits(
      gbuf32, 4, 4, false, AGX_G17P_MAX_BYTES_PER_SAMPLE, 32768, 2048);
   verify_tilebuffer_invariants(&tib32, 4);
   EXPECT_FALSE(tib32.spilled[0]);
   EXPECT_FALSE(tib32.spilled[1]);
   EXPECT_TRUE(tib32.spilled[2]);
   EXPECT_FALSE(tib32.spilled[3]);
   EXPECT_EQ(tib32.sample_size_B, 32u);

   /* 4x MSAA on 64 KiB (M5 / G17S): 64 B/sample cap.
    * Greedy descending alignment places 16+16+16+8+4 = 60 B and spills RGBA16F
    * (8 B). Optimal packing keeps 16+16+16+8+8 = 64 B resident and spills only
    * R32F (4 B). */
   enum pipe_format gbuf64[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32_FLOAT,
      PIPE_FORMAT_R32_FLOAT,
      PIPE_FORMAT_R16G16B16A16_FLOAT,
   };
   const auto tib64 = agx_build_tilebuffer_layout_resident(
      gbuf64, 6, 4, false, AGX_MAX_RENDER_TARGETS * 16, 65536, 2048, 0);
   verify_tilebuffer_invariants(&tib64, 6);
   EXPECT_FALSE(tib64.spilled[0]);
   EXPECT_FALSE(tib64.spilled[1]);
   EXPECT_FALSE(tib64.spilled[2]);
   EXPECT_FALSE(tib64.spilled[3]);
   EXPECT_TRUE(tib64.spilled[4]);
   EXPECT_FALSE(tib64.spilled[5]);
   EXPECT_EQ(tib64.sample_size_B, 64u);
}

TEST(Tilebuffer, G18GMultisampleRGB565EightByteSlot)
{
   /* G18G 2x/4x RGB565 blend epilogs widen LD_TILE(F16, mask=7) to mask=15
    * (8 bytes), so each 3-channel F16 target receives an 8-byte aligned 8-byte
    * slot in G18G's 96 KiB multisample tiles. */
   enum pipe_format pair[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_B5G6R5_UNORM,
      PIPE_FORMAT_B5G6R5_UNORM,
      PIPE_FORMAT_R5G6B5_UNORM,
   };
   for (unsigned samples : {2u, 4u}) {
      const auto tib = agx_build_tilebuffer_layout_resident(
         pair, 3, samples, false, 48, 98304, 2048, 0);
      verify_tilebuffer_invariants(&tib, 3);
      EXPECT_FALSE(agx_tilebuffer_spills(&tib));
      EXPECT_EQ(agx_tilebuffer_offset_B(&tib, 0), 0u);
      EXPECT_EQ(agx_tilebuffer_offset_B(&tib, 1), 8u);
      EXPECT_EQ(agx_tilebuffer_offset_B(&tib, 2), 16u);
      EXPECT_EQ(tib.sample_size_B, 24u);
   }

   /* Mixed RGBA8 + B5G6R5 places B5G6R5 at an 8-byte boundary without padding
    * inside the group. */
   enum pipe_format mixed[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_B5G6R5_UNORM,
      PIPE_FORMAT_R8_UNORM,
   };
   const auto mixed_tib = agx_build_tilebuffer_layout_resident(
      mixed, 3, 4, false, 48, 98304, 2048, 0);
   verify_tilebuffer_invariants(&mixed_tib, 3);
   EXPECT_FALSE(agx_tilebuffer_spills(&mixed_tib));
   EXPECT_EQ(agx_tilebuffer_offset_B(&mixed_tib, 1), 0u);
   EXPECT_EQ(agx_tilebuffer_offset_B(&mixed_tib, 0), 8u);
   EXPECT_EQ(agx_tilebuffer_offset_B(&mixed_tib, 2), 12u);

   /* Non-G18G (<=64 KiB) and 1x layouts keep compact 6-byte packing. */
   const auto non_g18 = agx_build_tilebuffer_layout_resident(
      pair, 2, 4, false, 64, 65536, 2048, 0);
   verify_tilebuffer_invariants(&non_g18, 2);
   EXPECT_EQ(agx_tilebuffer_offset_B(&non_g18, 0), 0u);
   EXPECT_EQ(agx_tilebuffer_offset_B(&non_g18, 1), 6u);
}

TEST(Tilebuffer, G17PClassifyMrtAllCombinations)
{
   EXPECT_EQ(agx_g17p_classify_mrt(NULL), AGX_G17P_MRT_NONE);
   EXPECT_FALSE(agx_g17p_rt0_tile_layout_supported(NULL));

   /* 0 active RTs across sample counts (including nr_samples == 0). */
   for (uint8_t samples : {0u, 1u, 2u, 4u, 8u}) {
      struct agx_tilebuffer_layout empty = {
         .sample_size_B = (uint8_t)(samples > 1 ? 8 : 0),
         .nr_samples = samples,
         .tile_size = 32 * 32,
      };
      EXPECT_EQ(agx_g17p_classify_mrt(&empty), AGX_G17P_MRT_NONE);
      if (samples == 0 || samples == 1 || samples == 2 || samples == 4)
         EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&empty));
      else
         EXPECT_FALSE(agx_g17p_rt0_tile_layout_supported(&empty));
   }

   /* 1 active RT in slot 0 and every sparse slot 1..7 must classify as NONE,
    * while preserving rt0_tile_layout_supported() parity across compact and
    * sparse placements. */
   for (unsigned slot = 0; slot < AGX_MAX_RENDER_TARGETS; ++slot) {
      for (uint8_t samples : {1u, 2u, 4u, 8u}) {
         struct agx_tilebuffer_layout single = {
            .sample_size_B = 8,
            .nr_samples = samples,
            .tile_size = samples == 4 ? (uint16_t)(32 * 16) : (uint16_t)(32 * 32),
         };
         single.logical_format[slot] = PIPE_FORMAT_R8G8B8A8_UNORM;
         single._offset_B[slot] = 0;
         EXPECT_EQ(agx_g17p_classify_mrt(&single), AGX_G17P_MRT_NONE);
         EXPECT_EQ(agx_g17p_rt0_tile_layout_supported(&single), samples <= 4);

         /* A spilled empty slot must still be rejected. */
         single.spilled[(slot + 1) % AGX_MAX_RENDER_TARGETS] = true;
         EXPECT_FALSE(agx_g17p_rt0_tile_layout_supported(&single));
      }
   }

   /* 2..4 compact and sparse RGBA8 MRT layouts. */
   for (unsigned n = 2; n <= 4; ++n) {
      enum pipe_format fmts[AGX_MAX_RENDER_TARGETS] = {};
      for (unsigned i = 0; i < n; ++i)
         fmts[i] = (i & 1) ? PIPE_FORMAT_B8G8R8A8_UNORM : PIPE_FORMAT_R8G8B8A8_UNORM;
      struct agx_tilebuffer_layout tib =
         agx_build_tilebuffer_layout(fmts, n, 1, false);
      EXPECT_EQ(agx_g17p_classify_mrt(&tib), AGX_G17P_MRT_RGBA8);
      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));
   }

   /* Sparse {1, 5} RGBA8 pair and layered 2-RT RGBA8 pair. */
   {
      struct agx_tilebuffer_layout sparse = {
         .sample_size_B = 8,
         .nr_samples = 1,
         .tile_size = 32 * 32,
      };
      sparse.logical_format[1] = PIPE_FORMAT_R8G8B8A8_UNORM;
      sparse._offset_B[1] = 0;
      sparse.logical_format[5] = PIPE_FORMAT_B8G8R8X8_UNORM;
      sparse._offset_B[5] = 4;
      EXPECT_EQ(agx_g17p_classify_mrt(&sparse), AGX_G17P_MRT_RGBA8);
      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&sparse));

      sparse.layered = true;
      EXPECT_EQ(agx_g17p_classify_mrt(&sparse), AGX_G17P_MRT_MIXED);
      EXPECT_FALSE(agx_g17p_rt0_tile_layout_supported(&sparse));
   }

   /* RGBA32 (2..4) and R32_QUAD (4). */
   {
      enum pipe_format rgba32[4] = {
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
      };
      for (unsigned n = 2; n <= 4; ++n) {
         struct agx_tilebuffer_layout tib = {
            .sample_size_B = (uint8_t)(16 * n),
            .nr_samples = 1,
            .tile_size = 16 * 16,
         };
         for (unsigned i = 0; i < n; ++i) {
            tib.logical_format[i] = rgba32[i];
            tib._offset_B[i] = (uint8_t)(16 * i);
         }
         EXPECT_EQ(agx_g17p_classify_mrt(&tib), AGX_G17P_MRT_RGBA32);
         EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib));
      }

      struct agx_tilebuffer_layout quad = {
         .sample_size_B = 16,
         .nr_samples = 1,
         .tile_size = 32 * 32,
      };
      for (unsigned i = 0; i < 4; ++i) {
         quad.logical_format[i] = PIPE_FORMAT_R32_FLOAT;
         quad._offset_B[i] = (uint8_t)(4 * i);
      }
      EXPECT_EQ(agx_g17p_classify_mrt(&quad), AGX_G17P_MRT_R32_QUAD);
      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&quad));
   }

   /* WBOIT and R11G11B10 pair (including sparse placement). */
   {
      struct agx_tilebuffer_layout wboit = {
         .sample_size_B = 16,
         .nr_samples = 1,
         .tile_size = 32 * 32,
      };
      wboit.logical_format[2] = PIPE_FORMAT_R16G16B16A16_FLOAT;
      wboit._offset_B[2] = 0;
      wboit.logical_format[6] = PIPE_FORMAT_R8_UNORM;
      wboit._offset_B[6] = 8;
      EXPECT_EQ(agx_g17p_classify_mrt(&wboit), AGX_G17P_MRT_WBOIT);
      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&wboit));

      struct agx_tilebuffer_layout r11 = {
         .sample_size_B = 8,
         .nr_samples = 1,
         .tile_size = 32 * 32,
      };
      r11.logical_format[0] = PIPE_FORMAT_R11G11B10_FLOAT;
      r11._offset_B[0] = 0;
      r11.logical_format[3] = PIPE_FORMAT_R11G11B10_FLOAT;
      r11._offset_B[3] = 4;
      EXPECT_EQ(agx_g17p_classify_mrt(&r11), AGX_G17P_MRT_R11G11B10);
      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&r11));
   }

   /* Mixed MRT (2..8 RTs, 1x and MSAA 2x/4x, sparse, and rejection cases). */
   {
      enum pipe_format mixed_fmts[AGX_MAX_RENDER_TARGETS] = {
         PIPE_FORMAT_R16G16B16A16_FLOAT,
         PIPE_FORMAT_R8G8B8A8_UNORM,
         PIPE_FORMAT_R11G11B10_FLOAT,
         PIPE_FORMAT_R16G16_FLOAT,
         PIPE_FORMAT_R32_FLOAT,
         PIPE_FORMAT_R8G8_UNORM,
         PIPE_FORMAT_R8_UNORM,
         PIPE_FORMAT_R10G10B10A2_UNORM,
      };
      struct agx_tilebuffer_layout tib8 =
         agx_build_tilebuffer_layout(mixed_fmts, 8, 1, false);
      EXPECT_EQ(agx_g17p_classify_mrt(&tib8), AGX_G17P_MRT_MIXED);
      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&tib8));

      struct agx_tilebuffer_layout ms4 =
         agx_build_tilebuffer_layout(mixed_fmts, 2, 4, false);
      EXPECT_EQ(agx_g17p_classify_mrt(&ms4), AGX_G17P_MRT_MIXED);
      EXPECT_TRUE(agx_g17p_rt0_tile_layout_supported(&ms4));

      /* Overlapping byte ranges must be rejected by mixed-MRT classification. */
      struct agx_tilebuffer_layout overlap = tib8;
      overlap._offset_B[1] = overlap._offset_B[0];
      EXPECT_EQ(agx_g17p_classify_mrt(&overlap), AGX_G17P_MRT_NONE);

      /* Spilled attachment must be rejected. */
      struct agx_tilebuffer_layout spilled = tib8;
      spilled.spilled[4] = true;
      EXPECT_EQ(agx_g17p_classify_mrt(&spilled), AGX_G17P_MRT_NONE);
      EXPECT_FALSE(agx_g17p_rt0_tile_layout_supported(&spilled));
   }
}

TEST(Tilebuffer, G18G96KibMsaaWideSampleNoUscOverflow)
{
   enum pipe_format rgba32f_8[AGX_MAX_RENDER_TARGETS];
   for (unsigned i = 0; i < AGX_MAX_RENDER_TARGETS; ++i)
      rgba32f_8[i] = PIPE_FORMAT_R32G32B32A32_FLOAT;

   /* G18G 96 KiB resident budget with 2x MSAA and 8 RGBA32F targets produces
    * sample_size_B = 128 (> 120-byte USC_SHARED 4-bit stride limit) with
    * tile_size = 16x16 and total_size = 65536 (<= 64 KiB). Packing must leave
    * the legacy USC_SHARED record empty instead of asserting or overflowing
    * sample_stride_in_8_bytes. */
   struct agx_tilebuffer_layout tib = agx_build_tilebuffer_layout_with_limits(
      rgba32f_8, AGX_MAX_RENDER_TARGETS, 2, false, 128, 96 * 1024, 2048);

   EXPECT_FALSE(tib.native_imageblock);
   EXPECT_FALSE(agx_tilebuffer_spills(&tib));
   EXPECT_EQ(tib.sample_size_B, 128u);
   EXPECT_EQ(tib.tile_size, 16u * 16u);
   EXPECT_EQ(agx_tilebuffer_total_size(&tib), 65536u);

   struct agx_usc_shared_packed zero_usc = {};
   EXPECT_EQ(memcmp(&tib.usc, &zero_usc, sizeof(tib.usc)), 0);

   /* Re-packing via agx_tilebuffer_apply_first_mask() must preserve the empty
    * legacy USC_SHARED record rather than overflowing on re-pack. */
   agx_tilebuffer_apply_first_mask(&tib, 0x3);
   EXPECT_EQ(tib.sample_size_B, 128u);
   EXPECT_EQ(agx_tilebuffer_total_size(&tib), 65536u);
   EXPECT_EQ(memcmp(&tib.usc, &zero_usc, sizeof(tib.usc)), 0);

   /* Control: a layout within both 64 KiB and 120 B/sample still packs
    * USC_SHARED. */
   struct agx_tilebuffer_layout fits = agx_build_tilebuffer_layout_with_limits(
      rgba32f_8, 7, 2, false, 128, 96 * 1024, 2048);
   EXPECT_EQ(fits.sample_size_B, 112u);
   EXPECT_EQ(agx_tilebuffer_total_size(&fits), 112u * 2u * 16u * 16u);
   EXPECT_NE(memcmp(&fits.usc, &zero_usc, sizeof(fits.usc)), 0);
}
