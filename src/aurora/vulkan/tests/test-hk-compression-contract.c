/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#undef NDEBUG
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

#include "aurora/lib/agx_bytes.h"
#include "aurora/lib/agx_chip.h"
#include "drm-uapi/drm_fourcc.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "vk_alloc.h"
#include "hk_agx3b_compression.h"
#include "hk_agx3b_decompress.h"
#include "hk_agx3b_storage_decomp.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_native_descriptor.h"
#include "hk_physical_device.h"

static bool
format_list_has_interchange(struct hk_physical_device *pdev, VkFormat format,
                            VkFormatFeatureFlags2 *features_out)
{
   VkPhysicalDevice handle = hk_physical_device_to_handle(pdev);
   VkDrmFormatModifierPropertiesEXT mods1[8];
   VkDrmFormatModifierPropertiesListEXT list1 = {
      .sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT,
      .drmFormatModifierCount = ARRAY_SIZE(mods1),
      .pDrmFormatModifierProperties = mods1,
   };
   VkDrmFormatModifierProperties2EXT mods2[8];
   VkDrmFormatModifierPropertiesList2EXT list2 = {
      .sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_2_EXT,
      .pNext = &list1,
      .drmFormatModifierCount = ARRAY_SIZE(mods2),
      .pDrmFormatModifierProperties = mods2,
   };
   VkFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
      .pNext = &list2,
   };
   hk_GetPhysicalDeviceFormatProperties2(handle, format, &props);
   assert(list1.drmFormatModifierCount == list2.drmFormatModifierCount);

   bool found = false;
   for (uint32_t i = 0; i < list2.drmFormatModifierCount; ++i) {
      assert(mods1[i].drmFormatModifier == mods2[i].drmFormatModifier);
      assert(mods1[i].drmFormatModifierPlaneCount ==
             mods2[i].drmFormatModifierPlaneCount);
      if (mods2[i].drmFormatModifier == DRM_FORMAT_MOD_APPLE_INTERCHANGE) {
         assert(!found);
         assert(mods2[i].drmFormatModifierPlaneCount == 1);
         found = true;
         if (features_out)
            *features_out = mods2[i].drmFormatModifierTilingFeatures;
      }
   }
   return found;
}

static void
check_interchange_modifiers(struct hk_physical_device *pdev)
{
   static const VkFormat supported[] = {
      VK_FORMAT_B8G8R8A8_UNORM,
      VK_FORMAT_B8G8R8A8_SRGB,
      VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_R8G8B8A8_SRGB,
      VK_FORMAT_A2R10G10B10_UNORM_PACK32,
      VK_FORMAT_A2B10G10R10_UNORM_PACK32,
   };
   static const VkFormat unsupported[] = {
      VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_FORMAT_A2R10G10B10_UINT_PACK32,
      VK_FORMAT_A2B10G10R10_UINT_PACK32,
      VK_FORMAT_B10G11R11_UFLOAT_PACK32,
      VK_FORMAT_D32_SFLOAT,
   };

   const bool want_ix =
      agx_chip_gen9_interchange(pdev->dev.chip) &&
      !(pdev->dev.debug & AGX_DBG_NOCOMPRESS) &&
      !agx_compute_only(&pdev->dev);
   VkPhysicalDevice handle = hk_physical_device_to_handle(pdev);

   for (unsigned i = 0; i < ARRAY_SIZE(supported); ++i) {
      assert(hk_interchange_format(&pdev->dev, supported[i]) == want_ix);

      VkFormatFeatureFlags2 feats = 0;
      assert(format_list_has_interchange(pdev, supported[i], &feats) ==
             want_ix);
      if (want_ix) {
         assert(feats & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT);
         assert(feats & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT);
         assert(feats & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT);
         assert(feats & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT);
         assert(feats & VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT);
         assert(feats & VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT);
         assert(!(feats & (VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
                           VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT_EXT)));
      }

      VkPhysicalDeviceImageDrmFormatModifierInfoEXT mod_info = {
         .sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
         .drmFormatModifier = DRM_FORMAT_MOD_APPLE_INTERCHANGE,
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      };
      VkPhysicalDeviceImageFormatInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
         .pNext = &mod_info,
         .format = supported[i],
         .type = VK_IMAGE_TYPE_2D,
         .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_SAMPLED_BIT |
                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      };
      VkImageFormatProperties2 props = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
      };
      VkResult res =
         hk_GetPhysicalDeviceImageFormatProperties2(handle, &info, &props);
      if (want_ix) {
         assert(res == VK_SUCCESS);
         assert(props.imageFormatProperties.maxMipLevels == 1);
         assert(props.imageFormatProperties.maxArrayLayers == 1);
         assert(props.imageFormatProperties.sampleCounts ==
                VK_SAMPLE_COUNT_1_BIT);
      } else {
         assert(res == VK_ERROR_FORMAT_NOT_SUPPORTED);
      }
   }

   for (unsigned i = 0; i < ARRAY_SIZE(unsupported); ++i) {
      assert(!hk_interchange_format(&pdev->dev, unsupported[i]));
      assert(!format_list_has_interchange(pdev, unsupported[i], NULL));

      VkPhysicalDeviceImageDrmFormatModifierInfoEXT mod_info = {
         .sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
         .drmFormatModifier = DRM_FORMAT_MOD_APPLE_INTERCHANGE,
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      };
      VkPhysicalDeviceImageFormatInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
         .pNext = &mod_info,
         .format = unsupported[i],
         .type = VK_IMAGE_TYPE_2D,
         .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
         .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      };
      VkImageFormatProperties2 props = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
      };
      assert(hk_GetPhysicalDeviceImageFormatProperties2(handle, &info, &props) ==
             VK_ERROR_FORMAT_NOT_SUPPORTED);
   }
}

static bool
query_feedback_disables_color_compression(struct hk_physical_device *pdev)
{
   VkPhysicalDevice handle = hk_physical_device_to_handle(pdev);
   const VkImageUsageFlags base_usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
      VK_IMAGE_USAGE_TRANSFER_DST_BIT |
      VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT;

   VkHostImageCopyDevicePerformanceQueryEXT plain_hic = {
      .sType = VK_STRUCTURE_TYPE_HOST_IMAGE_COPY_DEVICE_PERFORMANCE_QUERY_EXT,
   };
   VkImageFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
      .pNext = &plain_hic,
   };
   VkPhysicalDeviceImageFormatInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .type = VK_IMAGE_TYPE_2D,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = base_usage,
   };
   assert(hk_GetPhysicalDeviceImageFormatProperties2(handle, &info, &props) ==
          VK_SUCCESS);

   VkHostImageCopyDevicePerformanceQueryEXT feedback_hic = {
      .sType = VK_STRUCTURE_TYPE_HOST_IMAGE_COPY_DEVICE_PERFORMANCE_QUERY_EXT,
   };
   props.pNext = &feedback_hic;
   info.usage = base_usage | VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
   assert(hk_GetPhysicalDeviceImageFormatProperties2(handle, &info, &props) ==
          VK_SUCCESS);

   /* Colour images with ATTACHMENT_FEEDBACK_LOOP_BIT_EXT always stay plain. */
   assert(feedback_hic.identicalMemoryLayout == VK_TRUE);
   assert(feedback_hic.optimalDeviceAccess == VK_TRUE);

   return !plain_hic.identicalMemoryLayout &&
          feedback_hic.identicalMemoryLayout;
}

static void
check_r11g11b10_eot_class(const struct agx_device *dev)
{
   const bool own_class = agx_chip_native_agx3(dev->chip);
   assert(hk_eot_r11g11b10_own_class(dev) == own_class);

   const enum pipe_format pbe =
      hk_eot_pbe_format(dev, PIPE_FORMAT_R11G11B10_FLOAT);
   const enum pipe_format key =
      hk_eot_key_format(dev, PIPE_FORMAT_R11G11B10_FLOAT);
   if (own_class) {
      assert(pbe == PIPE_FORMAT_R11G11B10_FLOAT);
      assert(key == PIPE_FORMAT_R10G10B10A2_UNORM);
   } else if (agx_rg11b10_tile_is_packed_float(dev->chip)) {
      assert(pbe == PIPE_FORMAT_R11G11B10_FLOAT);
      assert(key == PIPE_FORMAT_R11G11B10_FLOAT);
   } else {
      assert(pbe == PIPE_FORMAT_R32_UINT);
      assert(key == PIPE_FORMAT_R11G11B10_FLOAT);
   }
}

static bool
query_hic_detects_compression(struct hk_physical_device *pdev, VkFormat format,
                              VkImageCreateFlags flags,
                              VkImageUsageFlags usage)
{
   VkPhysicalDevice handle = hk_physical_device_to_handle(pdev);
   VkHostImageCopyDevicePerformanceQueryEXT hic = {
      .sType = VK_STRUCTURE_TYPE_HOST_IMAGE_COPY_DEVICE_PERFORMANCE_QUERY_EXT,
   };
   VkImageFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
      .pNext = &hic,
   };
   VkPhysicalDeviceImageFormatInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .flags = flags,
      .format = format,
      .type = VK_IMAGE_TYPE_2D,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage | VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT,
   };
   assert(hk_GetPhysicalDeviceImageFormatProperties2(handle, &info, &props) ==
          VK_SUCCESS);
   assert(hic.identicalMemoryLayout == hic.optimalDeviceAccess);
   return !hic.identicalMemoryLayout;
}

static bool
format_list_has_modifier(struct hk_physical_device *pdev, VkFormat format,
                         uint64_t modifier,
                         VkFormatFeatureFlags2 *features_out)
{
   VkPhysicalDevice handle = hk_physical_device_to_handle(pdev);
   VkDrmFormatModifierProperties2EXT mods[8];
   VkDrmFormatModifierPropertiesList2EXT list = {
      .sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_2_EXT,
      .drmFormatModifierCount = ARRAY_SIZE(mods),
      .pDrmFormatModifierProperties = mods,
   };
   VkFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
      .pNext = &list,
   };
   hk_GetPhysicalDeviceFormatProperties2(handle, format, &props);
   for (uint32_t i = 0; i < list.drmFormatModifierCount; ++i) {
      if (mods[i].drmFormatModifier == modifier) {
         if (features_out)
            *features_out = mods[i].drmFormatModifierTilingFeatures;
         return true;
      }
   }
   return false;
}

static void
check_hal200_format_and_modifier_contracts(struct hk_physical_device *pdev)
{
   const enum agx_chip chip = pdev->dev.chip;
   const bool nocompress = (pdev->dev.debug & AGX_DBG_NOCOMPRESS) != 0;
   const bool gen9 = !nocompress && agx_chip_native_agx3(chip);
   const bool m5 = !nocompress && agx_chip_hal300_path(chip);
   const bool legacy_g15_zls =
      agx_dev_g15_legacy_zls_compression_restricted(&pdev->dev);
   const bool cube_depth = (gen9 && !legacy_g15_zls) || m5;
   const VkImageUsageFlags color_rt =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   const VkImageUsageFlags depth_rt =
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

   /* 16-byte rgba32f colour compresses on native AGX3B/Gen9 and on
    * single-layer 2D M5 (hk_m5_color_compression_eligible); its cube form
    * compresses on Gen9 alone (M5 rejects 16B cube-compat). 1-8B
    * cube-compatible colour compresses on Gen9 and M5. */
   assert(query_hic_detects_compression(pdev, VK_FORMAT_R32G32B32A32_SFLOAT, 0,
                                        color_rt) == (gen9 || m5));
   assert(query_hic_detects_compression(
             pdev, VK_FORMAT_R32G32B32A32_SFLOAT,
             VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, color_rt) == gen9);
   assert(query_hic_detects_compression(
             pdev, VK_FORMAT_R8G8B8A8_UNORM,
             VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, color_rt) ==
          (gen9 || m5));

   assert(query_hic_detects_compression(pdev, VK_FORMAT_R8G8B8A8_UNORM, 0,
                                        VK_IMAGE_USAGE_SAMPLED_BIT) ==
          (gen9 || m5));

   /* Single-sample single-layer depth compresses across Gen9 and M5, while
    * cube-compatible (6-layer) depth arrays stay uncompressed on legacy G15
    * when agx_dev_g15_legacy_zls_compression_restricted() applies. */
   assert(query_hic_detects_compression(pdev, VK_FORMAT_D32_SFLOAT, 0,
                                        depth_rt) == (gen9 || m5));
   assert(query_hic_detects_compression(
             pdev, VK_FORMAT_D32_SFLOAT, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
             depth_rt) == cube_depth);
   assert(query_hic_detects_compression(pdev, VK_FORMAT_D32_SFLOAT_S8_UINT, 0,
                                        depth_rt) == (gen9 || m5));
   assert(query_hic_detects_compression(
             pdev, VK_FORMAT_D32_SFLOAT_S8_UINT,
             VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, depth_rt) == cube_depth);

   /* DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED advertisement and feature
    * stripping follow hk_chip_shared_compression_supported() across HAL200
    * (G16G/G17P) and M5. On M5, Gen10 compressed storage PBE retains
    * non-atomic storage features for hk_m5_shared_storage_compression_format()
    * while stripping storage on unsupported/atomic formats and all non-M5
    * chips. */
   const bool want_shared =
      !nocompress && hk_chip_shared_compression_supported(chip);
   const bool want_m5_storage =
      want_shared && hk_chip_supports_compressed_storage_pbe(chip);
   const VkFormatFeatureFlags2 storage_feats =
      VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
      VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
      VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
   static const VkFormat m5_shared_storage_formats[] = {
      VK_FORMAT_B8G8R8A8_UNORM,
      VK_FORMAT_B8G8R8A8_SRGB,
      VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_R8G8B8A8_SRGB,
      VK_FORMAT_A2B10G10R10_UNORM_PACK32,
      VK_FORMAT_A2R10G10B10_UNORM_PACK32,
      VK_FORMAT_R16G16B16A16_SFLOAT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(m5_shared_storage_formats); ++i) {
      VkFormatFeatureFlags2 feats = 0;
      assert(format_list_has_modifier(pdev, m5_shared_storage_formats[i],
                                      DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED,
                                      &feats) == want_shared);
      if (want_shared) {
         assert(feats & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT);
         assert(feats & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT);
         assert(!(feats & (VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT |
                           VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT_EXT)));
         if (want_m5_storage)
            assert((feats & storage_feats) == storage_feats);
         else
            assert(!(feats & storage_feats));
      }
   }
   static const VkFormat non_storage_shared_formats[] = {
      VK_FORMAT_R32_UINT,
      VK_FORMAT_R32_SINT,
      VK_FORMAT_R32_SFLOAT,
      VK_FORMAT_R8_UNORM,
      VK_FORMAT_R8G8B8A8_SNORM,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(non_storage_shared_formats); ++i) {
      VkFormatFeatureFlags2 feats = 0;
      assert(format_list_has_modifier(pdev, non_storage_shared_formats[i],
                                      DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED,
                                      &feats) == want_shared);
      if (want_shared) {
         assert(!(feats & (storage_feats |
                           VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT |
                           VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT_EXT)));
      }
   }
   assert(!format_list_has_modifier(pdev, VK_FORMAT_R32G32B32A32_SFLOAT,
                                    DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED,
                                    NULL));
}

static void
check_gen10_compressed_storage_view(struct hk_device *dev,
                                    struct hk_image *hk_img,
                                    VkImageViewType view_type,
                                    uint32_t base_mip_level,
                                    uint32_t level_count,
                                    uint32_t base_array_layer,
                                    uint32_t layer_count,
                                    bool check_storage)
{
   const struct ail_layout *layout = &hk_img->planes[0].layout;
   const uint64_t base_addr = hk_img->planes[0].addr;
   const uint64_t expect_buf =
      base_addr + ail_get_layer_offset_B(layout, base_array_layer);
   const uint64_t expect_meta =
      base_addr + layout->metadata_offset_B +
      (uint64_t)base_array_layer * layout->compression_layer_stride_B;
   assert((expect_buf & 0x3f) == 0);
   assert((expect_meta & 0xf) == 0);

   VkImageViewCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = hk_image_to_handle(hk_img),
      .viewType = view_type,
      .format = hk_img->vk.format,
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .baseMipLevel = base_mip_level,
         .levelCount = level_count,
         .baseArrayLayer = base_array_layer,
         .layerCount = layer_count,
      },
   };
   VkImageView view_handle = VK_NULL_HANDLE;
   assert(hk_CreateImageView(hk_device_to_handle(dev), &vi, NULL,
                             &view_handle) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_image_view, view, view_handle);

   /* Sampled and ro_storage Gen10 texture descriptors. */
   const uint32_t expect_sw_extent =
      u_minify(layout->width_px, base_mip_level) |
      (u_minify(layout->height_px, base_mip_level) << 16);
   struct AGX_TEXTURE_GEN10 ro_tex;
   assert(AGX_TEXTURE_GEN10_unpack(
      NULL, (const uint8_t *)view->planes[0].ro_storage.opaque, &ro_tex));
   assert(ro_tex.compressed && ro_tex.extended);
   assert(ro_tex.unk_mipmapped == (layout->levels > 1));
   assert(ro_tex.layout == AGX_LAYOUT_GPU);
   assert(ro_tex.channels == AGX_CHANNELS_R11G11B10);
   assert(ro_tex.type == AGX_TEXTURE_TYPE_FLOAT);
   assert(ro_tex.width == layout->width_px && ro_tex.height == layout->height_px);
   assert(ro_tex.address == expect_buf);
   assert(ro_tex.acceleration_buffer == expect_meta);
   assert(ro_tex.first_level == base_mip_level);
   assert(ro_tex.last_level == base_mip_level + level_count - 1);
   assert(ro_tex.page_aligned_layers == layout->page_aligned_layers);
   assert(ro_tex.depth == layer_count);
   assert(ro_tex.dimension ==
          (view_type == VK_IMAGE_VIEW_TYPE_2D ? AGX_TEXTURE_DIMENSION_2D
                                              : AGX_TEXTURE_DIMENSION_2D_ARRAY));
   assert(ro_tex.software_word == expect_sw_extent);

   struct AGX_TEXTURE_GEN10 sampled_tex;
   assert(AGX_TEXTURE_GEN10_unpack(
      NULL, (const uint8_t *)view->planes[0].sampled.opaque, &sampled_tex));
   assert(sampled_tex.compressed && sampled_tex.extended);
   assert(sampled_tex.unk_mipmapped == (layout->levels > 1));
   assert(sampled_tex.address == expect_buf);
   assert(sampled_tex.acceleration_buffer == expect_meta);
   assert(sampled_tex.first_level == base_mip_level);
   assert(sampled_tex.last_level == base_mip_level + level_count - 1);
   assert(sampled_tex.page_aligned_layers == layout->page_aligned_layers);
   assert(sampled_tex.software_word == expect_sw_extent);
   if (view_type == VK_IMAGE_VIEW_TYPE_CUBE) {
      assert(sampled_tex.dimension == AGX_TEXTURE_DIMENSION_CUBE);
      assert(sampled_tex.depth == layer_count / 6);
   } else if (view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) {
      assert(sampled_tex.dimension == AGX_TEXTURE_DIMENSION_CUBE_ARRAY);
      assert(sampled_tex.depth == layer_count / 6);
   } else {
      /* Sampled 2D views are 2D arrays too (agx_nir_lower_g17p_2d_to_array()) */
      assert(sampled_tex.dimension == AGX_TEXTURE_DIMENSION_2D_ARRAY);
      assert(sampled_tex.depth == layer_count);
   }

   if (check_storage) {
      /* On G17C native layer-operand stores must pack a valid Gen10 PBE with
       * zero store_window (no 3D/window fallback) and zero atomic sideband. */
      assert(view->planes[0].storage_pbe_valid);
      assert(view->planes[0].eot_pbe_valid);
      assert(view->planes[0].layered_eot_pbe_valid);
      assert(view->planes[0].storage_atomic_sw == 0);
      for (unsigned w = 0; w < ARRAY_SIZE(view->planes[0].storage_window); ++w)
         assert(view->planes[0].storage_window[w] == 0);

      const uint8_t *raw = (const uint8_t *)view->planes[0].storage.opaque;
      const uint64_t w0 = agx_load_le64(&raw[0]);
      const uint64_t w1 = agx_load_le64(&raw[8]);
      const uint64_t w2 = agx_load_le64(&raw[16]);
      const uint64_t w3 = agx_load_le64(&raw[24]);
      const bool expect_array = view_type != VK_IMAGE_VIEW_TYPE_2D;

      assert((w0 & 0xf) == (expect_array ? 3u : 2u));
      assert(((w0 >> 4) & 0x3) == 2u); /* AGX_PBE_LAYOUT_GPU */
      assert(((w0 >> 6) & 0x7f) == AGX_CHANNELS_R11G11B10);
      assert(((w0 >> 13) & 0x7) == AGX_TEXTURE_TYPE_FLOAT);
      assert((((w0 >> 24) & 0x7fff) + 1) == layout->width_px);
      assert((((w0 >> 39) & 0x7fff) + 1) == layout->height_px);
      assert(((w0 >> 60) & 1) ==
             (base_mip_level > 0 || hk_img->vk.mip_levels > 1));
      assert(((w0 >> 61) & 1) == 1); /* Gen10 compressed */
      assert(((w1 & ((UINT64_C(1) << 44) - 1)) << 4) == expect_buf);
      if (expect_array) {
         assert(((w1 >> 44) & 0xffff) == layer_count - 1);
         assert(((w1 >> 60) & 1) == layout->page_aligned_layers);
      } else {
         assert(((w1 >> 44) & 0xffff) == 0);
         assert(((w1 >> 60) & 1) == 0);
      }
      assert(((w1 >> 63) & 1) == 1); /* extended */
      assert(((w2 & ((UINT64_C(1) << 44) - 1)) << 4) == expect_meta);
      assert(((w2 >> 44) & 0xf) == base_mip_level);
      assert(((w2 >> 48) & 0xf) == hk_img->vk.mip_levels - 1);
      assert(w3 == 0);
   }

   hk_DestroyImageView(hk_device_to_handle(dev), view_handle, NULL);
}

static void
check_m5_r11_mipmapped_layered_storage(struct hk_physical_device *pdev)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_instance instance = {0};
   assert(dev);
   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   pdev->vk.instance = &instance.vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev.chip = pdev->dev.chip;
   dev->dev.debug = pdev->dev.debug;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);

   /* Minimal sampled_images heap so hk_CreateImageView exercises full
    * descriptor packing (ro_storage, sampled, storage PBE, EOT PBE). */
   const uint32_t heap_entries = 256;
   struct hk_native_texture_descriptor *heap =
      calloc(heap_entries, sizeof(*heap));
   assert(heap);
   simple_mtx_init(&dev->sampled_images.mutex, mtx_plain);
   dev->sampled_images.desc_size = sizeof(*heap);
   dev->sampled_images.alloc = heap_entries;
   dev->sampled_images.max_alloc = heap_entries;
   dev->sampled_images.next_desc = 1;
   dev->sampled_images.map = heap;
   dev->sampled_images.available.word_count = DIV_ROUND_UP(heap_entries, 64u);
   dev->sampled_images.available.words =
      calloc(dev->sampled_images.available.word_count,
             sizeof(*dev->sampled_images.available.words));
   assert(dev->sampled_images.available.words);

   VkDevice device = hk_device_to_handle(dev);
   const bool nocompress = (dev->dev.debug & AGX_DBG_NOCOMPRESS) != 0;
   const bool expect_r11_mip_array =
      !nocompress && hk_chip_supports_compressed_storage_pbe(dev->dev.chip) &&
      agx_chip_m5_layer_operand(dev->dev.chip);
   const uint64_t base_addr = UINT64_C(0x4000100000);

   /* 1. 32 layers x 6 levels (512x256 R11G11B10F 2D array): compressed levels
    * 0..4 (512x256 down to 32x16) plus uncompressed small mip tail at level 5
    * (16x8, where allocated_compressed is true but logically_compressed is
    * false). */
   {
      VkImageCreateInfo arr = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .flags = VK_IMAGE_CREATE_ALIAS_BIT,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_B10G11R11_UFLOAT_PACK32,
         .extent = { 512, 256, 1 },
         .mipLevels = 6,
         .arrayLayers = 32,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_STORAGE_BIT |
                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_SAMPLED_BIT |
                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      };
      VkImage image = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &arr, NULL, &image) == VK_SUCCESS);
      struct hk_image *hk_img = hk_image_from_handle(image);
      const struct ail_layout *layout = &hk_img->planes[0].layout;
      const bool expect_arr =
         expect_r11_mip_array ||
         (!nocompress &&
          hk_g17p_storage_rt_compression_eligible(dev->dev.chip, 0, &arr));
      assert(layout->compressed == expect_arr);

      if (expect_r11_mip_array) {
         assert(layout->page_aligned_layers);
         assert(!layout->writeable_image);
         assert((layout->layer_stride_B % AIL_PAGESIZE) == 0);
         assert(layout->compression_layer_stride_B > 0);
         assert((layout->compression_layer_stride_B % AIL_CACHELINE) == 0);
         assert(layout->metadata_offset_B ==
                (uint64_t)arr.arrayLayers * layout->layer_stride_B);
         assert(layout->size_B >=
                layout->metadata_offset_B +
                   (uint64_t)arr.arrayLayers *
                      layout->compression_layer_stride_B);

         /* Adjacent-layer isolation: body and metadata ranges are strictly
          * non-overlapping across all 32 layers. */
         for (uint32_t layer = 0; layer + 1 < arr.arrayLayers; ++layer) {
            const uint64_t body_lo = ail_get_layer_offset_B(layout, layer);
            const uint64_t body_hi = ail_get_layer_offset_B(layout, layer + 1);
            assert(body_hi - body_lo == layout->layer_stride_B);
            assert(body_hi <= layout->metadata_offset_B);

            const uint64_t meta_lo =
               layout->metadata_offset_B +
               (uint64_t)layer * layout->compression_layer_stride_B;
            const uint64_t meta_hi =
               layout->metadata_offset_B +
               (uint64_t)(layer + 1) * layout->compression_layer_stride_B;
            assert(meta_hi - meta_lo == layout->compression_layer_stride_B);
            assert(meta_hi <= layout->size_B);
         }

         /* Compressed levels (0..4) vs uncompressed small mip tail (5: 16x8). */
         for (uint32_t l = 0; l < 5; ++l) {
            assert(ail_is_level_logically_compressed(layout, l));
            assert(ail_is_level_allocated_compressed(layout, l));
            assert(!ail_is_level_twiddled_uncompressed(layout, l));
         }
         assert(!ail_is_level_logically_compressed(layout, 5));
         assert(ail_is_level_allocated_compressed(layout, 5));
         assert(ail_is_level_twiddled_uncompressed(layout, 5));

         hk_img->planes[0].addr = base_addr;

         /* Full array, nonzero view bases, single-layer 2D and adjacent-layer
          * partial-store views across compressed mips and the uncompressed
          * 16x8 tail. */
         for (uint32_t l = 0; l < arr.mipLevels; ++l) {
            check_gen10_compressed_storage_view(
               dev, hk_img, VK_IMAGE_VIEW_TYPE_2D_ARRAY, l, 1, 0, 32, true);
            check_gen10_compressed_storage_view(
               dev, hk_img, VK_IMAGE_VIEW_TYPE_2D_ARRAY, l, 1, 5, 7, true);
            check_gen10_compressed_storage_view(
               dev, hk_img, VK_IMAGE_VIEW_TYPE_2D_ARRAY, l, 1, 6, 1, true);
            check_gen10_compressed_storage_view(
               dev, hk_img, VK_IMAGE_VIEW_TYPE_2D, l, 1, 31, 1, true);

            struct hk_native_pbe_descriptor eot = {0};
            assert(hk_image_pack_eot_pbe(dev, hk_img, l, 0, &eot));
            assert(hk_image_pack_eot_pbe(dev, hk_img, l, 17, &eot));
            assert(hk_image_pack_eot_pbe(dev, hk_img, l, 31, &eot));
         }
         /* Multi-mip sampled view starting at nonzero baseMipLevel &
          * baseArrayLayer spanning both compressed levels and the 16x8 tail. */
         check_gen10_compressed_storage_view(
            dev, hk_img, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 2, 4, 5, 7, false);

         /* Raw NaN preservation path: R11G11B10 keeps its own EOT class,
          * supports in-place decompress on 2D arrays (refusing 3D), and packs
          * valid Gen10 FLOAT decompress textures for partial raw-NaN copies
          * with nonzero (level, layer, layer_count). */
         assert(hk_eot_pbe_format(&dev->dev, PIPE_FORMAT_R11G11B10_FLOAT) ==
                PIPE_FORMAT_R11G11B10_FLOAT);
         assert(hk_eot_key_format(&dev->dev, PIPE_FORMAT_R11G11B10_FLOAT) ==
                PIPE_FORMAT_R11G11B10_FLOAT);
         assert(hk_g17p_decompress_image_type_supported(VK_IMAGE_TYPE_2D));
         assert(!hk_g17p_decompress_image_type_supported(VK_IMAGE_TYPE_3D));
         uint32_t pack_mode = 0;
         assert(hk_g17p_decompress_pack_mode(AGX_CHANNELS_R11G11B10,
                                             &pack_mode));
         assert(pack_mode == LIBAGX_AGX3_DECOMPRESS_R11G11B10);
         for (uint32_t l = 0; l < 5; ++l) {
            const uint32_t w_tl =
               ail_metadata_width_tl((struct ail_layout *)layout, l);
            const uint32_t h_tl =
               ail_metadata_height_tl((struct ail_layout *)layout, l);
            assert(w_tl > 0 && h_tl > 0);
            assert(hk_compression_metadata_is_dense(w_tl, h_tl));
            struct AGX_TEXTURE dcfg = {
               AGX_TEXTURE_header,
               .dimension = AGX_TEXTURE_DIMENSION_2D_ARRAY,
               .layout = AGX_LAYOUT_GPU,
               .channels = AGX_CHANNELS_R11G11B10,
               .address = base_addr + ail_get_layer_offset_B(layout, 5),
               .first_level = l,
               .last_level = l,
               .unk_mipmapped = true,
               .compressed = true,
               .extended = true,
               .acceleration_buffer =
                  base_addr + layout->metadata_offset_B +
                  5u * layout->compression_layer_stride_B,
               .page_aligned_layers = layout->page_aligned_layers,
            };
            dcfg.width = layout->width_px;
            dcfg.height = layout->height_px;
            dcfg.depth = 7;
            hk_agx3_decompress_texture_format(10, AGX_CHANNELS_R11G11B10,
                                              &dcfg);
            assert(dcfg.type == AGX_TEXTURE_TYPE_FLOAT);
            assert(dcfg.swizzle_r == AGX_CHANNEL_R &&
                   dcfg.swizzle_g == AGX_CHANNEL_G &&
                   dcfg.swizzle_b == AGX_CHANNEL_B &&
                   dcfg.swizzle_a == AGX_CHANNEL_1);
            struct hk_native_texture_descriptor dtex = {0};
            assert(hk_pack_native_texture(10, &dtex, &dcfg));
         }
      }
      hk_DestroyImage(device, image, NULL);
   }

   /* 2. 6 cube faces x 7 levels (128x128 R11G11B10F cube-compatible array):
    * compressed levels 0..3 (128x128 down to 16x16) plus uncompressed small
    * mip tail levels 4..6 (8x8, 4x4, 2x2). */
   {
      VkImageCreateInfo cube = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT |
                  VK_IMAGE_CREATE_ALIAS_BIT,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_B10G11R11_UFLOAT_PACK32,
         .extent = { 128, 128, 1 },
         .mipLevels = 7,
         .arrayLayers = 6,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_STORAGE_BIT |
                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_SAMPLED_BIT |
                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      };
      VkImage image = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &cube, NULL, &image) == VK_SUCCESS);
      struct hk_image *hk_img = hk_image_from_handle(image);
      const struct ail_layout *layout = &hk_img->planes[0].layout;
      const bool expect_cube =
         expect_r11_mip_array ||
         (!nocompress &&
          hk_g17p_storage_rt_compression_eligible(dev->dev.chip, 0, &cube));
      assert(layout->compressed == expect_cube);

      if (expect_r11_mip_array) {
         assert(layout->page_aligned_layers);
         assert(!layout->writeable_image);
         assert((layout->layer_stride_B % AIL_PAGESIZE) == 0);
         assert((layout->compression_layer_stride_B % AIL_CACHELINE) == 0);
         for (uint32_t l = 0; l < 4; ++l) {
            assert(ail_is_level_logically_compressed(layout, l));
            assert(ail_is_level_allocated_compressed(layout, l));
         }
         for (uint32_t l = 4; l < 7; ++l) {
            assert(!ail_is_level_logically_compressed(layout, l));
            assert(!ail_is_level_allocated_compressed(layout, l));
            assert(ail_is_level_twiddled_uncompressed(layout, l));
         }

         hk_img->planes[0].addr = base_addr;
         for (uint32_t l = 0; l < cube.mipLevels; ++l) {
            check_gen10_compressed_storage_view(
               dev, hk_img, VK_IMAGE_VIEW_TYPE_CUBE, l, 1, 0, 6, true);
            check_gen10_compressed_storage_view(
               dev, hk_img, VK_IMAGE_VIEW_TYPE_2D_ARRAY, l, 1, 2, 4, true);
            for (uint32_t face = 0; face < 6; ++face) {
               check_gen10_compressed_storage_view(
                  dev, hk_img, VK_IMAGE_VIEW_TYPE_2D, l, 1, face, 1, true);
               struct hk_native_pbe_descriptor eot = {0};
               assert(hk_image_pack_eot_pbe(dev, hk_img, l, face, &eot));
            }
         }
         check_gen10_compressed_storage_view(
            dev, hk_img, VK_IMAGE_VIEW_TYPE_CUBE, 1, 6, 0, 6, false);
      }
      hk_DestroyImage(device, image, NULL);
   }

   /* 3. Mutable-format and raw-NaN cast contracts: listing only R11G11B10F
    * compresses on G17C; listing an incompatible format (R32_UINT) or omitting
    * the format list stays uncompressed everywhere. */
   {
      const VkFormat r11_only[] = { VK_FORMAT_B10G11R11_UFLOAT_PACK32 };
      const VkFormat r11_and_r32u[] = {
         VK_FORMAT_B10G11R11_UFLOAT_PACK32,
         VK_FORMAT_R32_UINT,
      };
      VkImageFormatListCreateInfo fmt_list = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
         .viewFormatCount = ARRAY_SIZE(r11_only),
         .pViewFormats = r11_only,
      };
      VkImageCreateInfo mut = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .pNext = &fmt_list,
         .flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_ALIAS_BIT,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_B10G11R11_UFLOAT_PACK32,
         .extent = { 128, 128, 1 },
         .mipLevels = 7,
         .arrayLayers = 6,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      };
      VkImage image = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &mut, NULL, &image) == VK_SUCCESS);
      const bool expect_mut =
         expect_r11_mip_array ||
         (!nocompress &&
          hk_g17p_storage_rt_compression_eligible(dev->dev.chip, 0, &mut));
      assert(hk_image_from_handle(image)->planes[0].layout.compressed ==
             expect_mut);
      hk_DestroyImage(device, image, NULL);

      fmt_list.viewFormatCount = ARRAY_SIZE(r11_and_r32u);
      fmt_list.pViewFormats = r11_and_r32u;
      assert(hk_CreateImage(device, &mut, NULL, &image) == VK_SUCCESS);
      assert(!hk_image_from_handle(image)->planes[0].layout.compressed);
      hk_DestroyImage(device, image, NULL);

      mut.pNext = NULL;
      assert(hk_CreateImage(device, &mut, NULL, &image) == VK_SUCCESS);
      assert(!hk_image_from_handle(image)->planes[0].layout.compressed);
      hk_DestroyImage(device, image, NULL);
   }

   /* 4. Non-B10G11R11 mipmapped layered storage stays uncompressed on Gen10
    * (avoiding partial-tile storage-PBE contention and power-of-two slab
    * overflow on compute-written mipmapped arrays), while single-level 3D
    * storage volumes stay uncompressed across all Gen10 chips (non-storage 3D
    * color targets retain hk_m5_color_compression_eligible()). */
   {
      static const VkFormat mip_array_formats[] = {
         VK_FORMAT_R8_UNORM,
         VK_FORMAT_R16_SFLOAT,
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_R8G8B8A8_SRGB,
         VK_FORMAT_B8G8R8A8_UNORM,
         VK_FORMAT_A2B10G10R10_UNORM_PACK32,
         VK_FORMAT_R32_SFLOAT,
         VK_FORMAT_R16G16_SFLOAT,
         VK_FORMAT_R16G16B16A16_SFLOAT,
         VK_FORMAT_R32G32_SFLOAT,
      };
      for (unsigned i = 0; i < ARRAY_SIZE(mip_array_formats); ++i) {
         const VkFormat fmt = mip_array_formats[i];
         /* Keep base layer >= 16 KiB AIL_PAGESIZE even for 1-byte R8. */
         const uint32_t dim = fmt == VK_FORMAT_R8_UNORM ? 256 : 128;
         const VkFormat srgb_pair[] = {
            VK_FORMAT_R8G8B8A8_SRGB,
            VK_FORMAT_R8G8B8A8_UNORM,
         };
         const VkImageFormatListCreateInfo srgb_list = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
            .viewFormatCount = ARRAY_SIZE(srgb_pair),
            .pViewFormats = srgb_pair,
         };
         const bool is_srgb = fmt == VK_FORMAT_R8G8B8A8_SRGB;
         VkImageCreateInfo other = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext = is_srgb ? &srgb_list : NULL,
            .flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT |
                     (is_srgb ? (VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                                 VK_IMAGE_CREATE_EXTENDED_USAGE_BIT)
                              : 0),
            .imageType = VK_IMAGE_TYPE_2D,
            .format = fmt,
            .extent = { dim, dim, 1 },
            .mipLevels = 6,
            .arrayLayers = 6,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_STORAGE_BIT |
                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT |
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT,
         };
         VkImage image = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &other, NULL, &image) == VK_SUCCESS);
         struct hk_image *hk_img = hk_image_from_handle(image);
         const struct ail_layout *layout = &hk_img->planes[0].layout;
         const bool expect_g17p_storage_rt =
            !nocompress &&
            hk_g17p_storage_rt_compression_eligible(dev->dev.chip, 0, &other);
         assert(layout->compressed == expect_g17p_storage_rt);
         hk_DestroyImage(device, image, NULL);
      }

      /* 16-byte mipmapped layered storage stays uncompressed on all Gen10
       * chips (layered M5 storage is restricted to 1-8 byte texels). */
      {
         VkImageCreateInfo wide = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_R32G32B32A32_SFLOAT,
            .extent = { 128, 128, 1 },
            .mipLevels = 6,
            .arrayLayers = 6,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_STORAGE_BIT |
                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT,
         };
         VkImage image = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &wide, NULL, &image) == VK_SUCCESS);
         const bool expect_g17p_storage_rt =
            !nocompress &&
            hk_g17p_storage_rt_compression_eligible(dev->dev.chip, 0, &wide);
         assert(hk_image_from_handle(image)->planes[0].layout.compressed ==
                expect_g17p_storage_rt);
         hk_DestroyImage(device, image, NULL);
      }

      /* Negative atomic/mutable/format checks for mipmapped 2D-array storage
       * on G17S/G17C: must always fail closed. */
      {
         static const VkFormat bad_mip_formats[] = {
            VK_FORMAT_R32_UINT,
            VK_FORMAT_R32_SINT,
            VK_FORMAT_R16_UNORM,
            VK_FORMAT_R16_UINT,
         };
         for (unsigned i = 0; i < ARRAY_SIZE(bad_mip_formats); ++i) {
            VkImageCreateInfo bad = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
               .imageType = VK_IMAGE_TYPE_2D,
               .format = bad_mip_formats[i],
               .extent = { 128, 128, 1 },
               .mipLevels = 4,
               .arrayLayers = 4,
               .samples = VK_SAMPLE_COUNT_1_BIT,
               .tiling = VK_IMAGE_TILING_OPTIMAL,
               .usage = VK_IMAGE_USAGE_STORAGE_BIT |
                        VK_IMAGE_USAGE_SAMPLED_BIT,
            };
            VkImage image = VK_NULL_HANDLE;
            assert(hk_CreateImage(device, &bad, NULL, &image) == VK_SUCCESS);
            assert(!hk_image_from_handle(image)->planes[0].layout.compressed);
            hk_DestroyImage(device, image, NULL);
         }

         /* R8 storage-only (no COLOR_ATTACHMENT_BIT), mutable R32_SFLOAT,
          * R32_SFLOAT with float atomics, and R32G32_UINT aliased to R64_UINT
          * must all stay uncompressed. */
         VkImageCreateInfo r8_so = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_R8_UNORM,
            .extent = { 256, 256, 1 },
            .mipLevels = 4,
            .arrayLayers = 4,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
         };
         VkImage image = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &r8_so, NULL, &image) == VK_SUCCESS);
         assert(!hk_image_from_handle(image)->planes[0].layout.compressed);
         hk_DestroyImage(device, image, NULL);

         VkImageCreateInfo r32f_mut = r8_so;
         r32f_mut.format = VK_FORMAT_R32_SFLOAT;
         r32f_mut.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
         assert(hk_CreateImage(device, &r32f_mut, NULL, &image) == VK_SUCCESS);
         assert(!hk_image_from_handle(image)->planes[0].layout.compressed);
         hk_DestroyImage(device, image, NULL);

         dev->vk.enabled_features.shaderImageFloat32AtomicAdd = true;
         r32f_mut.flags = 0;
         assert(hk_CreateImage(device, &r32f_mut, NULL, &image) == VK_SUCCESS);
         assert(!hk_image_from_handle(image)->planes[0].layout.compressed);
         hk_DestroyImage(device, image, NULL);
         dev->vk.enabled_features.shaderImageFloat32AtomicAdd = false;

         const VkFormat r64_alias_list[] = {
            VK_FORMAT_R32G32_UINT,
            VK_FORMAT_R64_UINT,
         };
         const VkImageFormatListCreateInfo r64_list = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
            .viewFormatCount = ARRAY_SIZE(r64_alias_list),
            .pViewFormats = r64_alias_list,
         };
         VkImageCreateInfo r32g32_mut = r8_so;
         r32g32_mut.format = VK_FORMAT_R32G32_UINT;
         r32g32_mut.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
         r32g32_mut.pNext = &r64_list;
         assert(hk_CreateImage(device, &r32g32_mut, NULL, &image) ==
                VK_SUCCESS);
         assert(!hk_image_from_handle(image)->planes[0].layout.compressed);
         hk_DestroyImage(device, image, NULL);

         r32g32_mut.pNext = NULL;
         assert(hk_CreateImage(device, &r32g32_mut, NULL, &image) ==
                VK_SUCCESS);
         assert(!hk_image_from_handle(image)->planes[0].layout.compressed);
         hk_DestroyImage(device, image, NULL);
      }

      /* 5. 3D storage volumes stay uncompressed across all Gen10 chips
       * (avoiding partial-tile PBE contention, trilinear 2-slice decode
       * amplification, and power-of-two slab inflation), while non-storage 3D
       * color targets keep hk_m5_color_compression_eligible(). */
      static const VkFormat vol_formats[] = {
         VK_FORMAT_R8_UNORM,
         VK_FORMAT_R16_SFLOAT,
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_A2B10G10R10_UNORM_PACK32,
         VK_FORMAT_R32_SFLOAT,
         VK_FORMAT_R16G16_SFLOAT,
         VK_FORMAT_R16G16B16A16_SFLOAT,
         VK_FORMAT_R32G32_SFLOAT,
      };
      const uint32_t vol_depths[] = { 1, 8 };
      for (unsigned fi = 0; fi < ARRAY_SIZE(vol_formats); ++fi) {
         for (unsigned di = 0; di < ARRAY_SIZE(vol_depths); ++di) {
            const VkFormat fmt = vol_formats[fi];
            const uint32_t depth = vol_depths[di];
            VkImageCreateInfo vol3d = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
               .flags = VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT |
                        VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT |
                        VK_IMAGE_CREATE_ALIAS_BIT,
               .imageType = VK_IMAGE_TYPE_3D,
               .format = fmt,
               .extent = { 64, 64, depth },
               .mipLevels = 1,
               .arrayLayers = 1,
               .samples = VK_SAMPLE_COUNT_1_BIT,
               .tiling = VK_IMAGE_TILING_OPTIMAL,
               .usage = VK_IMAGE_USAGE_STORAGE_BIT |
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                        VK_IMAGE_USAGE_SAMPLED_BIT |
                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            };
            VkImage image = VK_NULL_HANDLE;
            assert(hk_CreateImage(device, &vol3d, NULL, &image) == VK_SUCCESS);
            assert(!hk_image_from_handle(image)->planes[0].layout.compressed);
            hk_DestroyImage(device, image, NULL);

            /* Removing STORAGE_BIT restores non-storage 3D color compression. */
            VkImageCreateInfo vol3d_rt = vol3d;
            vol3d_rt.usage &= ~VK_IMAGE_USAGE_STORAGE_BIT;
            assert(hk_CreateImage(device, &vol3d_rt, NULL, &image) ==
                   VK_SUCCESS);
            const bool expect_3d_rt =
               !nocompress &&
               (hk_m5_color_compression_eligible(dev->dev.chip, 0, &vol3d_rt) ||
                hk_hal200_compression_eligible(dev->dev.chip,
                                               dev->dev.params.chip_id, 0,
                                               &vol3d_rt,
                                               dev->dev.params.features));
            assert(hk_image_from_handle(image)->planes[0].layout.compressed ==
                   expect_3d_rt);
            hk_DestroyImage(device, image, NULL);
         }
      }

      /* Negative 3D storage controls: mipLevels > 1, B10G11R11, 16-byte
       * RGBA32F, depth > HK_M5_STORE_MAX_SLICES, HOST_TRANSFER_BIT_EXT,
       * R32_UINT, R32_SINT, R32_SFLOAT + mutable/float atomics, R32G32_UINT +
       * mutable, R8 storage-only, R16_UNORM, external memory, disjoint, and
       * <16x16. */
      const VkImageCreateInfo vol_base = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_3D,
         .format = VK_FORMAT_R16G16B16A16_SFLOAT,
         .extent = { 64, 64, 8 },
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      };
      VkExternalMemoryImageCreateInfo vol_ext = {
         .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
         .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      };
      const VkFormat vol_r64_fmts[] = {
         VK_FORMAT_R32G32_UINT,
         VK_FORMAT_R64_UINT,
      };
      const VkImageFormatListCreateInfo vol_r64_list = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
         .viewFormatCount = ARRAY_SIZE(vol_r64_fmts),
         .pViewFormats = vol_r64_fmts,
      };
      for (unsigned k = 0; k < 14; ++k) {
         VkImageCreateInfo neg3d = vol_base;
         switch (k) {
         case 0: neg3d.mipLevels = 2; break;
         case 1: neg3d.format = VK_FORMAT_B10G11R11_UFLOAT_PACK32; break;
         case 2: neg3d.format = VK_FORMAT_R32G32B32A32_SFLOAT; break;
         case 3: neg3d.extent.depth = HK_M5_STORE_MAX_SLICES + 1; break;
         case 4: neg3d.usage |= VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT; break;
         case 5: neg3d.format = VK_FORMAT_R32_UINT; break;
         case 6: neg3d.format = VK_FORMAT_R32_SINT; break;
         case 7:
            neg3d.format = VK_FORMAT_R32_SFLOAT;
            neg3d.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            break;
         case 8:
            neg3d.format = VK_FORMAT_R32G32_UINT;
            neg3d.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            neg3d.pNext = &vol_r64_list;
            break;
         case 9: neg3d.format = VK_FORMAT_R8_UNORM; break;
         case 10: neg3d.format = VK_FORMAT_R16_UNORM; break;
         case 11: neg3d.pNext = &vol_ext; break;
         case 12: neg3d.flags = VK_IMAGE_CREATE_DISJOINT_BIT; break;
         case 13: neg3d.extent.width = 8; break;
         }
         VkImage image = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &neg3d, NULL, &image) == VK_SUCCESS);
         assert(!hk_image_from_handle(image)->planes[0].layout.compressed);
         hk_DestroyImage(device, image, NULL);
      }

      dev->vk.enabled_features.shaderImageFloat32Atomics = true;
      VkImageCreateInfo vol_r32f = vol_base;
      vol_r32f.format = VK_FORMAT_R32_SFLOAT;
      VkImage image = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &vol_r32f, NULL, &image) == VK_SUCCESS);
      assert(!hk_image_from_handle(image)->planes[0].layout.compressed);
      hk_DestroyImage(device, image, NULL);
      dev->vk.enabled_features.shaderImageFloat32Atomics = false;

      VkImageCreateInfo subpage = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_B10G11R11_UFLOAT_PACK32,
         .extent = { 32, 32, 1 }, /* 4096 B < 16384 B AIL_PAGESIZE */
         .mipLevels = 6,
         .arrayLayers = 6,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      };
      assert(hk_CreateImage(device, &subpage, NULL, &image) == VK_SUCCESS);
      assert(!hk_image_from_handle(image)->planes[0].layout.compressed);
      hk_DestroyImage(device, image, NULL);

      subpage.extent = (VkExtent3D){ 128, 128, 1 };
      subpage.arrayLayers = HK_M5_STORE_MAX_SLICES + 1;
      assert(hk_CreateImage(device, &subpage, NULL, &image) == VK_SUCCESS);
      assert(!hk_image_from_handle(image)->planes[0].layout.compressed);
      hk_DestroyImage(device, image, NULL);

      struct AGX_PBE pbe_3d_mip = {
         AGX_PBE_header,
         .dimension = AGX_TEXTURE_DIMENSION_3D,
         .layout = AGX_LAYOUT_GPU,
         .channels = AGX_CHANNELS_R11G11B10,
         .type = AGX_TEXTURE_TYPE_FLOAT,
         .swizzle_r = AGX_CHANNEL_R,
         .swizzle_g = AGX_CHANNEL_G,
         .swizzle_b = AGX_CHANNEL_B,
         .swizzle_a = AGX_CHANNEL_A,
         .level = 1,
         .unk_mipmapped = true,
         .buffer = base_addr,
         .page_aligned_layers = true,
         .compressed = true,
         .extended = true,
         .acceleration_buffer = base_addr + 0x100000,
      };
      pbe_3d_mip.width = 128;
      pbe_3d_mip.height = 128;
      pbe_3d_mip.layers = 6;
      pbe_3d_mip.levels = 6;
      struct hk_native_pbe_descriptor packed = {0};
      assert(!hk_pack_native_pbe(10, &packed, &pbe_3d_mip));
   }

   free(dev->sampled_images.available.words);
   free(dev->sampled_images.replay.words);
   simple_mtx_destroy(&dev->sampled_images.mutex);
   free(heap);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&instance.vk.base);
   pdev->vk.instance = NULL;
   free(dev);
}

static void
check_m5_layered_storage_compression(struct hk_physical_device *pdev)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_instance instance = {0};
   assert(dev);
   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   pdev->vk.instance = &instance.vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev.chip = pdev->dev.chip;
   dev->dev.params.features = pdev->dev.params.features;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   VkDevice device = hk_device_to_handle(dev);

   const bool expect_m5 = hk_chip_supports_compressed_storage_pbe(dev->dev.chip);

   /* 512x512 and 128x128 6-face B10G11R11_UFLOAT_PACK32 storage cubemaps
    * (single-level, page-aligned layers) and RGBA16F storage cubemaps
    * compress across all Gen10 / HAL300 parts (M5 and G18G) and stay plain
    * on HAL200. */
   const uint32_t cube_sizes[] = { 512, 128 };
   for (unsigned i = 0; i < ARRAY_SIZE(cube_sizes); ++i) {
      VkImageCreateInfo cube = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT |
                  VK_IMAGE_CREATE_ALIAS_BIT,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_B10G11R11_UFLOAT_PACK32,
         .extent = { cube_sizes[i], cube_sizes[i], 1 },
         .mipLevels = 1,
         .arrayLayers = 6,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_STORAGE_BIT |
                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_SAMPLED_BIT |
                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      };
      VkImage image = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &cube, NULL, &image) == VK_SUCCESS);
      struct hk_image *hk_img = hk_image_from_handle(image);
      const struct ail_layout *layout = &hk_img->planes[0].layout;
      const bool expect_r11 =
         expect_m5 ||
         hk_g17p_storage_rt_compression_eligible(dev->dev.chip, 0, &cube);
      assert(layout->compressed == expect_r11);
      if (expect_m5) {
         assert(layout->page_aligned_layers);
         assert(!layout->writeable_image);
         assert(layout->compression_layer_stride_B > 0);
         /* Verify single-face 2D EOT PBE packs cleanly for every face. */
         hk_img->planes[0].addr = UINT64_C(0x4000100000);
         for (unsigned face = 0; face < 6; ++face) {
            struct hk_native_pbe_descriptor eot = {0};
            assert(hk_image_pack_eot_pbe(dev, hk_img, 0, face, &eot));
         }
         /* Verify 2D-array and 3D Gen10 compressed storage PBE descriptors
          * pack cleanly for this layout. */
         struct AGX_PBE pbe = {
            AGX_PBE_header,
            .dimension = agx_chip_m5_layer_operand(dev->dev.chip)
                            ? AGX_TEXTURE_DIMENSION_2D_ARRAY
                            : AGX_TEXTURE_DIMENSION_3D,
            .layout = AGX_LAYOUT_GPU,
            .channels = AGX_CHANNELS_R11G11B10,
            .type = AGX_TEXTURE_TYPE_FLOAT,
            .swizzle_r = AGX_CHANNEL_R,
            .swizzle_g = AGX_CHANNEL_G,
            .swizzle_b = AGX_CHANNEL_B,
            .swizzle_a = AGX_CHANNEL_A,
            .level = 0,
            .buffer = UINT64_C(0x4000100000),
            .page_aligned_layers = layout->page_aligned_layers,
            .compressed = true,
            .extended = true,
            .acceleration_buffer =
               UINT64_C(0x4000100000) + layout->metadata_offset_B,
         };
         pbe.width = layout->width_px;
         pbe.height = layout->height_px;
         pbe.layers = 6;
         struct hk_native_pbe_descriptor packed = {0};
         assert(hk_pack_native_pbe(agx_chip_descriptor_generation(dev->dev.chip),
                                   &packed, &pbe));
      }
      hk_DestroyImage(device, image, NULL);

      /* RGBA16F single-level 6-face storage cubemap compresses on every
       * Gen10/HAL300 chip (including G18G), and both single-face 2D EOT PBEs
       * and 2D-array/3D compressed storage PBEs pack cleanly. */
      cube.format = VK_FORMAT_R16G16B16A16_SFLOAT;
      assert(hk_CreateImage(device, &cube, NULL, &image) == VK_SUCCESS);
      hk_img = hk_image_from_handle(image);
      layout = &hk_img->planes[0].layout;
      const bool expect_rgba16f =
         expect_m5 ||
         hk_g17p_storage_rt_compression_eligible(dev->dev.chip, 0, &cube);
      assert(layout->compressed == expect_rgba16f);
      if (expect_m5) {
         assert(layout->page_aligned_layers);
         assert(!layout->writeable_image);
         assert(layout->compression_layer_stride_B > 0);
         hk_img->planes[0].addr = UINT64_C(0x4000100000);
         for (unsigned face = 0; face < 6; ++face) {
            struct hk_native_pbe_descriptor eot = {0};
            assert(hk_image_pack_eot_pbe(dev, hk_img, 0, face, &eot));
         }
         struct AGX_PBE pbe = {
            AGX_PBE_header,
            .dimension = (agx_chip_m5_layer_operand(dev->dev.chip) ||
                          dev->dev.chip == AGX_CHIP_G18G)
                            ? AGX_TEXTURE_DIMENSION_2D_ARRAY
                            : AGX_TEXTURE_DIMENSION_3D,
            .layout = AGX_LAYOUT_GPU,
            .channels = AGX_CHANNELS_R16G16B16A16,
            .type = AGX_TEXTURE_TYPE_FLOAT,
            .swizzle_r = AGX_CHANNEL_R,
            .swizzle_g = AGX_CHANNEL_G,
            .swizzle_b = AGX_CHANNEL_B,
            .swizzle_a = AGX_CHANNEL_A,
            .level = 0,
            .buffer = UINT64_C(0x4000100000),
            .page_aligned_layers = layout->page_aligned_layers,
            .compressed = true,
            .extended = true,
            .acceleration_buffer =
               UINT64_C(0x4000100000) + layout->metadata_offset_B,
         };
         pbe.width = layout->width_px;
         pbe.height = layout->height_px;
         pbe.layers = 6;
         struct hk_native_pbe_descriptor packed = {0};
         assert(hk_pack_native_pbe(agx_chip_descriptor_generation(dev->dev.chip),
                                   &packed, &pbe));
      }
      hk_DestroyImage(device, image, NULL);
   }

   /* Negative contracts for layered M5 storage compression:
    *  1. mipLevels > 1 with arrayLayers > 1 (qualified only for
    *     B10G11R11_UFLOAT_PACK32 on parts with agx_chip_m5_layer_operand();
    *     other formats and 3D-lowered M5 parts stay single-level only)
    *  2. arrayLayers > HK_M5_STORE_MAX_SLICES (2048)
    *  3. 16-byte formats (R32G32B32A32_SFLOAT)
    *  4. Sub-page layers (< AIL_PAGESIZE, where 2D array uses compact 2 KiB stride) */
   const bool expect_native_layered_mips =
      expect_m5 && agx_chip_m5_layer_operand(dev->dev.chip);
   VkImageCreateInfo neg = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_B10G11R11_UFLOAT_PACK32,
      .extent = { 128, 128, 1 },
      .mipLevels = 2,
      .arrayLayers = 6,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   VkImage image = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &neg, NULL, &image) == VK_SUCCESS);
   const bool expect_agx3b_storage_rt_r11 =
      hk_g17p_storage_rt_compression_eligible(dev->dev.chip, 0, &neg);
   assert(hk_image_from_handle(image)->planes[0].layout.compressed ==
          (expect_native_layered_mips || expect_agx3b_storage_rt_r11));
   hk_DestroyImage(device, image, NULL);

   neg.format = VK_FORMAT_R16G16B16A16_SFLOAT;
   assert(hk_CreateImage(device, &neg, NULL, &image) == VK_SUCCESS);
   const bool expect_g17p_storage_rt =
      hk_g17p_storage_rt_compression_eligible(dev->dev.chip, 0, &neg);
   assert(hk_image_from_handle(image)->planes[0].layout.compressed ==
          expect_g17p_storage_rt);
   hk_DestroyImage(device, image, NULL);
   neg.format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;

   neg.flags = 0;
   neg.mipLevels = 1;
   neg.arrayLayers = HK_M5_STORE_MAX_SLICES + 1;
   assert(hk_CreateImage(device, &neg, NULL, &image) == VK_SUCCESS);
   assert(hk_image_from_handle(image)->planes[0].layout.compressed ==
          hk_g17p_storage_rt_compression_eligible(dev->dev.chip, 0, &neg));
   hk_DestroyImage(device, image, NULL);

   neg.arrayLayers = 6;
   neg.format = VK_FORMAT_R32G32B32A32_SFLOAT;
   assert(hk_CreateImage(device, &neg, NULL, &image) == VK_SUCCESS);
   assert(hk_image_from_handle(image)->planes[0].layout.compressed ==
          hk_g17p_storage_rt_compression_eligible(dev->dev.chip, 0, &neg));
   hk_DestroyImage(device, image, NULL);

   neg.format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
   neg.extent = (VkExtent3D){ 32, 32, 1 }; /* 4096 B < 16384 B AIL_PAGESIZE */
   assert(hk_CreateImage(device, &neg, NULL, &image) == VK_SUCCESS);
   assert(hk_image_from_handle(image)->planes[0].layout.compressed ==
          hk_g17p_storage_rt_compression_eligible(dev->dev.chip, 0, &neg));
   hk_DestroyImage(device, image, NULL);

   /* M5 R32_SFLOAT storage image compression must turn off whenever any
    * sparseImageFloat32Atomic* feature is enabled (hk_float_image_atomics()). */
   VkImageCreateInfo r32f = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R32_SFLOAT,
      .extent = { 128, 128, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   assert(hk_CreateImage(device, &r32f, NULL, &image) == VK_SUCCESS);
   assert(hk_image_from_handle(image)->planes[0].layout.compressed == expect_m5);
   hk_DestroyImage(device, image, NULL);

   for (unsigned mode = 0; mode < 3; ++mode) {
      dev->vk.enabled_features.sparseImageFloat32Atomics = (mode == 0);
      dev->vk.enabled_features.sparseImageFloat32AtomicAdd = (mode == 1);
      dev->vk.enabled_features.sparseImageFloat32AtomicMinMax = (mode == 2);
      assert(hk_CreateImage(device, &r32f, NULL, &image) == VK_SUCCESS);
      assert(!hk_image_from_handle(image)->planes[0].layout.compressed);
      hk_DestroyImage(device, image, NULL);
   }
   dev->vk.enabled_features.sparseImageFloat32Atomics = false;
   dev->vk.enabled_features.sparseImageFloat32AtomicAdd = false;
   dev->vk.enabled_features.sparseImageFloat32AtomicMinMax = false;

   /* Of the 16-bit single-channel storage images, only R16_SFLOAT is
    * compressed (hk_m5_storage_compression_eligible()). */
   static const VkFormat r16_formats[] = {
      VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16_UNORM, VK_FORMAT_R16_SNORM,
      VK_FORMAT_R16_UINT,   VK_FORMAT_R16_SINT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(r16_formats); ++i) {
      VkImageCreateInfo r16 = r32f;
      r16.format = r16_formats[i];
      assert(hk_CreateImage(device, &r16, NULL, &image) == VK_SUCCESS);
      assert(hk_image_from_handle(image)->planes[0].layout.compressed ==
             (expect_m5 && r16.format == VK_FORMAT_R16_SFLOAT));
      hk_DestroyImage(device, image, NULL);
   }

   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&instance.vk.base);
   pdev->vk.instance = NULL;
   free(dev);
}

static void
check_msaa_stencil_usage(struct hk_device *dev)
{
   VkDevice device = hk_device_to_handle(dev);
   dev->dev.params.features |= DRM_ASAHI_FEATURE_M5_DEPTH_MSAA_COMPRESSION |
                               DRM_ASAHI_FEATURE_M5_STENCIL_MSAA_COMPRESSION;
   VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
      .extent = {1048, 492, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };

   /* Internal sampling for resolves must not qualify only the stencil plane
    * for compression. Plane 0 (D32 -> R32_UINT) compresses across non-sampled
    * transfer usage subsets too, while plane 1 stays plain without declared
    * sampling (and is always kept plain whenever plane 0 is plain).
    */
   const VkImageStencilUsageCreateInfo stencil = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO,
      .stencilUsage = info.usage,
   };
   const struct {
      VkSampleCountFlagBits samples;
      bool sampled, separate, depth_compressed, stencil_compressed;
   } cases[] = {
      { VK_SAMPLE_COUNT_4_BIT, false, false, true,  false },
      { VK_SAMPLE_COUNT_2_BIT, false, false, true,  false },
      { VK_SAMPLE_COUNT_4_BIT, true,  false, true,  true  },
      { VK_SAMPLE_COUNT_4_BIT, true,  true,  true,  false },
      { VK_SAMPLE_COUNT_1_BIT, false, false, true,  true  },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      info.samples = cases[i].samples;
      info.pNext = cases[i].separate ? &stencil : NULL;
      info.usage = stencil.stencilUsage |
                   (cases[i].sampled ? VK_IMAGE_USAGE_SAMPLED_BIT : 0);

      VkImage image;
      assert(hk_CreateImage(device, &info, NULL, &image) == VK_SUCCESS);
      const struct hk_image *img = hk_image_from_handle(image);
      assert(img->plane_count == 2);
      assert(img->planes[0].layout.compressed == cases[i].depth_compressed);
      assert(img->planes[1].layout.compressed == cases[i].stencil_compressed);
      if (info.samples > 1)
         assert(img->vk.stencil_usage & VK_IMAGE_USAGE_SAMPLED_BIT);
      hk_DestroyImage(device, image, NULL);
   }

   /* Depth-plain + stencil-compressed is forbidden by HAL300 MSAA ZLS even
    * when separate stencilUsage omits the depth-disqualifying usage. */
   const VkImageStencilUsageCreateInfo stencil_only_sampled = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO,
      .stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                      VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   VkImageCreateInfo depth_plain_info = info;
   depth_plain_info.samples = VK_SAMPLE_COUNT_4_BIT;
   depth_plain_info.pNext = &stencil_only_sampled;
   depth_plain_info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
   {
      VkImage image;
      assert(hk_CreateImage(device, &depth_plain_info, NULL, &image) ==
             VK_SUCCESS);
      const struct hk_image *img = hk_image_from_handle(image);
      assert(img->plane_count == 2);
      assert(!img->planes[0].layout.compressed);
      assert(!img->planes[1].layout.compressed);
      hk_DestroyImage(device, image, NULL);
   }

   /* Real-world vkd3d-proton / zink MSAA depth creation flags + format list
    * + feedback-loop usage compress plane 0 (and plane 1 without TRANSFER_DST). */
   const VkFormat ds_list_fmts[] = { VK_FORMAT_D32_SFLOAT_S8_UINT };
   const VkImageFormatListCreateInfo ds_list = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
      .viewFormatCount = ARRAY_SIZE(ds_list_fmts),
      .pViewFormats = ds_list_fmts,
   };
   VkImageCreateInfo real_msaa_ds = info;
   real_msaa_ds.samples = VK_SAMPLE_COUNT_4_BIT;
   real_msaa_ds.pNext = &ds_list;
   real_msaa_ds.flags =
      VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
      VK_IMAGE_CREATE_EXTENDED_USAGE_BIT |
      VK_IMAGE_CREATE_SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_BIT_EXT;
   real_msaa_ds.usage =
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
      VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
   {
      VkImage image;
      assert(hk_CreateImage(device, &real_msaa_ds, NULL, &image) == VK_SUCCESS);
      const struct hk_image *img = hk_image_from_handle(image);
      assert(img->planes[0].layout.compressed);
      assert(img->planes[1].layout.compressed);
      hk_DestroyImage(device, image, NULL);
   }
   real_msaa_ds.usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   {
      VkImage image;
      assert(hk_CreateImage(device, &real_msaa_ds, NULL, &image) == VK_SUCCESS);
      const struct hk_image *img = hk_image_from_handle(image);
      assert(img->planes[0].layout.compressed);
      assert(!img->planes[1].layout.compressed);
      hk_DestroyImage(device, image, NULL);
   }

   /* HAL300 1x D16_UNORM_S8_UINT (both planes, including mutable format list)
    * and standalone S8_UINT compress including with feedback-loop usage. */
   const VkFormat d16s8_list_fmts[] = { VK_FORMAT_D16_UNORM_S8_UINT };
   const VkImageFormatListCreateInfo d16s8_list = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
      .viewFormatCount = ARRAY_SIZE(d16s8_list_fmts),
      .pViewFormats = d16s8_list_fmts,
   };
   VkImageCreateInfo d16s8 = info;
   d16s8.format = VK_FORMAT_D16_UNORM_S8_UINT;
   d16s8.samples = VK_SAMPLE_COUNT_1_BIT;
   d16s8.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
   d16s8.pNext = &d16s8_list;
   d16s8.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                 VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                 VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
   {
      VkImage image;
      assert(hk_CreateImage(device, &d16s8, NULL, &image) == VK_SUCCESS);
      const struct hk_image *img = hk_image_from_handle(image);
      assert(img->plane_count == 2);
      assert(img->planes[0].layout.compressed);
      assert(img->planes[1].layout.compressed);
      hk_DestroyImage(device, image, NULL);
   }
   VkImageCreateInfo s8 = d16s8;
   s8.format = VK_FORMAT_S8_UINT;
   s8.flags = 0;
   s8.pNext = NULL;
   {
      VkImage image;
      assert(hk_CreateImage(device, &s8, NULL, &image) == VK_SUCCESS);
      const struct hk_image *img = hk_image_from_handle(image);
      assert(img->plane_count == 1);
      assert(img->planes[0].layout.compressed);
      hk_DestroyImage(device, image, NULL);
   }
}

static void
check_m5_image_creation(struct hk_physical_device *pdev)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_instance instance = {0};
   assert(dev);
   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   pdev->vk.instance = &instance.vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev.chip = pdev->dev.chip;
   dev->dev.params.features = pdev->dev.params.features;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   VkDevice device = hk_device_to_handle(dev);

   const bool m5_storage = hk_chip_supports_compressed_storage_pbe(pdev->dev.chip);
   const uint64_t comp_mod = DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED;
   const uint64_t mod_pair[] = {
      DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED,
      DRM_FORMAT_MOD_APPLE_GPU_TILED,
   };

   VkPhysicalDeviceImageDrmFormatModifierInfoEXT query_mod = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
      .drmFormatModifier = comp_mod,
   };
   VkPhysicalDeviceExternalImageFormatInfo query_external = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
      .pNext = &query_mod,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };
   VkPhysicalDeviceImageFormatInfo2 query = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .pNext = &query_external,
      .format = VK_FORMAT_B8G8R8A8_UNORM,
      .type = VK_IMAGE_TYPE_2D,
      .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
      .flags = VK_IMAGE_CREATE_ALIAS_BIT,
   };
   VkImageFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
   };
   assert((hk_GetPhysicalDeviceImageFormatProperties2(
              hk_physical_device_to_handle(pdev), &query, &props) ==
           VK_SUCCESS) == m5_storage);

   /* Atomic-capable and non-whitelisted formats remain rejected for shared
    * compressed storage even on M5. */
   query.format = VK_FORMAT_R32_UINT;
   assert(hk_GetPhysicalDeviceImageFormatProperties2(
             hk_physical_device_to_handle(pdev), &query, &props) ==
          VK_ERROR_FORMAT_NOT_SUPPORTED);
   query.format = VK_FORMAT_R8_UNORM;
   assert(hk_GetPhysicalDeviceImageFormatProperties2(
             hk_physical_device_to_handle(pdev), &query, &props) ==
          VK_ERROR_FORMAT_NOT_SUPPORTED);

   VkImageDrmFormatModifierListCreateInfoEXT list = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
      .drmFormatModifierCount = ARRAY_SIZE(mod_pair),
      .pDrmFormatModifiers = mod_pair,
   };
   VkExternalMemoryImageCreateInfo external = {
      .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
      .pNext = &list,
      .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };
   VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .pNext = &external,
      .flags = VK_IMAGE_CREATE_ALIAS_BIT,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_B8G8R8A8_UNORM,
      .extent = {2560, 1440, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
   };
   VkImage image = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &info, NULL, &image) == VK_SUCCESS);
   struct hk_image *hk_img = hk_image_from_handle(image);
   assert(hk_img->vk.drm_format_mod ==
          (m5_storage ? DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED
                      : DRM_FORMAT_MOD_APPLE_GPU_TILED));
   assert(hk_img->planes[0].layout.compressed == m5_storage);
   assert(hk_img->planes[0].layout.writeable_image == !m5_storage);

   if (m5_storage) {
      /* Verify exporter (storage swapchain) and importer (compositor sampled +
       * render target + feedback loop) derive the exact same compressed layout
       * and metadata offset. */
      const struct ail_layout exp_layout = hk_img->planes[0].layout;
      const uint64_t exp_pitch = ail_get_wsi_stride_B(&exp_layout, 0);

      VkSubresourceLayout imp_plane = {.rowPitch = exp_pitch};
      VkImageDrmFormatModifierExplicitCreateInfoEXT import_mod = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
         .drmFormatModifier = comp_mod,
         .drmFormatModifierPlaneCount = 1,
         .pPlaneLayouts = &imp_plane,
      };
      VkExternalMemoryImageCreateInfo import_ext = {
         .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
         .pNext = &import_mod,
         .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      };
      VkImageCreateInfo import_info = info;
      import_info.pNext = &import_ext;
      import_info.flags = 0;
      import_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                          VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
      VkImage imported = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &import_info, NULL, &imported) == VK_SUCCESS);
      const struct ail_layout imp_layout =
         hk_image_from_handle(imported)->planes[0].layout;
      assert(imp_layout.compressed);
      assert(!imp_layout.writeable_image);
      assert(imp_layout.size_B == exp_layout.size_B);
      assert(imp_layout.metadata_offset_B == exp_layout.metadata_offset_B);
      assert(ail_get_wsi_stride_B(&imp_layout, 0) == exp_pitch);
      hk_DestroyImage(device, imported, NULL);

      /* Atomic-capable format with only the compressed modifier must be rejected. */
      VkImageDrmFormatModifierListCreateInfoEXT comp_only = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
         .drmFormatModifierCount = 1,
         .pDrmFormatModifiers = &comp_mod,
      };
      VkExternalMemoryImageCreateInfo atomic_ext = {
         .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
         .pNext = &comp_only,
         .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      };
      VkImageCreateInfo atomic_info = info;
      atomic_info.pNext = &atomic_ext;
      atomic_info.format = VK_FORMAT_R32_UINT;
      VkImage rejected = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &atomic_info, NULL, &rejected) ==
             VK_ERROR_UNKNOWN);
   }
   hk_DestroyImage(device, image, NULL);

   if (agx_chip_hal300_path(dev->dev.chip))
      check_msaa_stencil_usage(dev);

   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&instance.vk.base);
   pdev->vk.instance = NULL;
   free(dev);
}

static void
check_image_creation(struct hk_physical_device *pdev)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_instance instance = {0};
   assert(dev);
   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   pdev->vk.instance = &instance.vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev.chip = pdev->dev.chip;
   dev->dev.params.features = pdev->dev.params.features;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   VkDevice device = hk_device_to_handle(dev);

   VkImageStencilUsageCreateInfo stencil = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO,
      .stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                      VK_IMAGE_USAGE_HOST_TRANSFER_BIT,
   };
   VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .pNext = &stencil,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
      .extent = {64, 64, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
   };
   VkImage image;
   assert(hk_CreateImage(device, &info, NULL, &image) == VK_SUCCESS);
   assert(hk_image_from_handle(image)->planes[0].layout.compressed);
   assert(!hk_image_from_handle(image)->planes[1].layout.compressed);
   hk_DestroyImage(device, image, NULL);

   const bool expect_msaa_color = agx_chip_native_agx3(pdev->dev.chip);
   VkImageCreateInfo msaa_color = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {64, 64, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_2_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
   assert(hk_CreateImage(device, &msaa_color, NULL, &image) == VK_SUCCESS);
   assert(hk_image_from_handle(image)->planes[0].layout.compressed ==
          expect_msaa_color);
   hk_DestroyImage(device, image, NULL);
   msaa_color.samples = VK_SAMPLE_COUNT_4_BIT;
   msaa_color.arrayLayers = 4;
   assert(hk_CreateImage(device, &msaa_color, NULL, &image) == VK_SUCCESS);
   assert(hk_image_from_handle(image)->planes[0].layout.compressed ==
          expect_msaa_color);
   hk_DestroyImage(device, image, NULL);
   msaa_color.format = VK_FORMAT_R32G32B32A32_SFLOAT;
   assert(hk_CreateImage(device, &msaa_color, NULL, &image) == VK_SUCCESS);
   assert(!hk_image_from_handle(image)->planes[0].layout.compressed);
   hk_DestroyImage(device, image, NULL);

   const uint64_t modifier = DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED;
   VkImageDrmFormatModifierListCreateInfoEXT list = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
      .drmFormatModifierCount = 1,
      .pDrmFormatModifiers = &modifier,
   };
   VkExternalMemoryImageCreateInfo external = {
      .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
      .pNext = &list,
      .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };
   info.pNext = &external;
   info.format = VK_FORMAT_R8G8B8A8_UNORM;
   info.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
   info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   info.extent = (VkExtent3D){8, 8, 1};
   assert(hk_CreateImage(device, &info, NULL, &image) == VK_ERROR_UNKNOWN);
   info.extent = (VkExtent3D){64, 64, 1};
   assert(hk_CreateImage(device, &info, NULL, &image) == VK_SUCCESS);
   hk_DestroyImage(device, image, NULL);
   info.usage |= VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
   assert(hk_CreateImage(device, &info, NULL, &image) == VK_ERROR_UNKNOWN);

   VkPhysicalDeviceImageDrmFormatModifierInfoEXT query_mod = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
      .drmFormatModifier = modifier,
   };
   VkPhysicalDeviceExternalImageFormatInfo query_external = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
      .pNext = &query_mod,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };
   VkPhysicalDeviceImageFormatInfo2 query = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .pNext = &query_external,
      .format = info.format,
      .type = info.imageType,
      .tiling = info.tiling,
      .usage = info.usage,
   };
   VkExternalImageFormatProperties external_props = {
      .sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES,
   };
   VkImageFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
      .pNext = &external_props,
   };
   assert(hk_GetPhysicalDeviceImageFormatProperties2(
             hk_physical_device_to_handle(pdev), &query, &props) ==
          VK_SUCCESS);
   assert(external_props.externalMemoryProperties.externalMemoryFeatures &
          VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT);

   VkSubresourceLayout layout = {.rowPitch = 64 * 4};
   VkImageDrmFormatModifierExplicitCreateInfoEXT import = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
      .drmFormatModifier = modifier,
      .drmFormatModifierPlaneCount = 1,
      .pPlaneLayouts = &layout,
   };
   external.pNext = &import;
   assert(hk_CreateImage(device, &info, NULL, &image) == VK_SUCCESS);
   assert(hk_image_from_handle(image)->planes[0].layout.compressed);
   hk_DestroyImage(device, image, NULL);
   layout.rowPitch += 64;
   assert(hk_CreateImage(device, &info, NULL, &image) ==
          VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT);

   /* VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT keeps Gen9 compression enabled
    * (metadata is initialized to solid zero on transition out of the layout). */
   VkImageCreateInfo zi = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { 64, 64, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT,
   };
   assert(hk_CreateImage(device, &zi, NULL, &image) == VK_SUCCESS);
   assert(hk_image_from_handle(image)->planes[0].layout.compressed);
   hk_DestroyImage(device, image, NULL);

   const bool full_gen9_zls =
      !agx_dev_g15_legacy_zls_compression_restricted(&dev->dev);
   zi.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
   zi.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
              VK_IMAGE_USAGE_SAMPLED_BIT |
              VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
              VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   assert(hk_CreateImage(device, &zi, NULL, &image) == VK_SUCCESS);
   assert(hk_image_from_handle(image)->planes[0].layout.compressed);
   assert(hk_image_from_handle(image)->planes[1].layout.compressed ==
          full_gen9_zls);
   hk_DestroyImage(device, image, NULL);

   /* 4x MSAA depth and layered depth stay plain on legacy G15 and compress
    * on 27.2 G15, G16G, and G17P. */
   VkImageCreateInfo d_msaa = zi;
   d_msaa.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   d_msaa.format = VK_FORMAT_D32_SFLOAT;
   d_msaa.samples = VK_SAMPLE_COUNT_4_BIT;
   assert(hk_CreateImage(device, &d_msaa, NULL, &image) == VK_SUCCESS);
   assert(hk_image_from_handle(image)->planes[0].layout.compressed ==
          full_gen9_zls);
   hk_DestroyImage(device, image, NULL);

   VkImageCreateInfo d_arr = zi;
   d_arr.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   d_arr.format = VK_FORMAT_D32_SFLOAT;
   d_arr.arrayLayers = 2;
   assert(hk_CreateImage(device, &d_arr, NULL, &image) == VK_SUCCESS);
   assert(hk_image_from_handle(image)->planes[0].layout.compressed ==
          full_gen9_zls);
   hk_DestroyImage(device, image, NULL);

   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&instance.vk.base);
   pdev->vk.instance = NULL;
   free(dev);
}

static void
check_image_view_usage_gated_descs(struct hk_physical_device *pdev)
{
   struct hk_instance instance = {0};
   struct hk_device *dev = calloc(1, sizeof(*dev));
   assert(dev);
   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   list_inithead(&instance.vk.debug_report.callbacks);
   pdev->dev.chip = AGX_CHIP_G17S;
   pdev->vk.instance = &instance.vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev.chip = pdev->dev.chip;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);

   const uint32_t heap_entries = 64;
   struct hk_native_texture_descriptor *heap =
      calloc(heap_entries, sizeof(*heap));
   assert(heap);
   simple_mtx_init(&dev->sampled_images.mutex, mtx_plain);
   dev->sampled_images.desc_size = sizeof(*heap);
   dev->sampled_images.alloc = heap_entries;
   dev->sampled_images.max_alloc = heap_entries;
   dev->sampled_images.next_desc = 1;
   dev->sampled_images.map = heap;
   dev->sampled_images.available.word_count = DIV_ROUND_UP(heap_entries, 64u);
   dev->sampled_images.available.words =
      calloc(dev->sampled_images.available.word_count,
             sizeof(*dev->sampled_images.available.words));
   assert(dev->sampled_images.available.words);

   VkDevice device = hk_device_to_handle(dev);
   const uint64_t base_addr = UINT64_C(0x4000100000);

   /* Helper lambda-equivalent via inline blocks: live slots = next_desc - 1 - free_count */
#define HEAP_LIVE()                                                            \
   ((dev->sampled_images.next_desc - 1u) - dev->sampled_images.available.count)

   /* 1. SAMPLED | TRANSFER_DST texture: 1 heap slot (SAMPLED only, no EMRT/PBE). */
   {
      VkImageCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .extent = {256, 256, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      };
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      img->planes[0].addr = base_addr;
      assert(!img->app_attachment);

      VkImageViewCreateInfo vi = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = img_h,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      VkImageView vh = VK_NULL_HANDLE;
      assert(hk_CreateImageView(device, &vi, NULL, &vh) == VK_SUCCESS);
      struct hk_image_view *v = hk_image_view_from_handle(vh);
      assert(v->planes[0].sampled_heap_index != 0);
      assert(v->planes[0].emrt_read_heap_index == 0);
      assert(v->planes[0].storage_heap_index == 0);
      assert(v->planes[0].input_heap_index == 0);
      assert(!v->planes[0].eot_pbe_valid);
      assert(!v->planes[0].layered_eot_pbe_valid);
      assert(!v->planes[0].emrt_pbe_valid);
      assert(!v->planes[0].storage_pbe_valid);
      assert(HEAP_LIVE() == 1);
      hk_DestroyImageView(device, vh, NULL);
      assert(HEAP_LIVE() == 0);

      /* Driver-internal COLOR_ATTACHMENT view on the same TRANSFER_DST image
       * still packs EOT PBE for meta clears/blits with 0 heap slots. */
      VkImageViewUsageCreateInfo meta_u = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      };
      vi.pNext = &meta_u;
      vi.flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA;
      assert(hk_CreateImageView(device, &vi, NULL, &vh) == VK_SUCCESS);
      v = hk_image_view_from_handle(vh);
      assert(v->planes[0].eot_pbe_valid);
      assert(v->planes[0].layered_eot_pbe_valid);
      assert(!v->planes[0].emrt_pbe_valid);
      assert(v->planes[0].sampled_heap_index == 0);
      assert(v->planes[0].emrt_read_heap_index == 0);
      assert(HEAP_LIVE() == 0);
      hk_DestroyImageView(device, vh, NULL);
      hk_DestroyImage(device, img_h, NULL);
   }

   /* 2. COLOR_ATTACHMENT-only view: 1 heap slot (EMRT_READ only, no SAMPLED). */
   {
      VkImageCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .extent = {256, 256, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      };
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      img->planes[0].addr = base_addr;
      assert(img->app_attachment);

      VkImageViewCreateInfo vi = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = img_h,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      VkImageView vh = VK_NULL_HANDLE;
      assert(hk_CreateImageView(device, &vi, NULL, &vh) == VK_SUCCESS);
      struct hk_image_view *v = hk_image_view_from_handle(vh);
      assert(v->planes[0].sampled_heap_index == 0);
      assert(v->planes[0].emrt_read_heap_index != 0);
      assert(v->planes[0].eot_pbe_valid);
      assert(v->planes[0].layered_eot_pbe_valid);
      assert(v->planes[0].emrt_pbe_valid);
      assert(!v->planes[0].storage_pbe_valid);
      assert(HEAP_LIVE() == 1);
      hk_DestroyImageView(device, vh, NULL);
      assert(HEAP_LIVE() == 0);
      hk_DestroyImage(device, img_h, NULL);
   }

   /* 3. STORAGE | TRANSFER_DST view: 1 heap slot (STORAGE only, no SAMPLED/EMRT). */
   {
      VkImageCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .extent = {256, 256, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      };
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      img->planes[0].addr = base_addr;

      VkImageViewCreateInfo vi = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = img_h,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      VkImageView vh = VK_NULL_HANDLE;
      assert(hk_CreateImageView(device, &vi, NULL, &vh) == VK_SUCCESS);
      struct hk_image_view *v = hk_image_view_from_handle(vh);
      assert(v->planes[0].sampled_heap_index == 0);
      assert(v->planes[0].storage_heap_index != 0);
      assert(v->planes[0].emrt_read_heap_index == 0);
      assert(v->planes[0].storage_pbe_valid);
      assert(!v->planes[0].eot_pbe_valid);
      assert(!v->planes[0].emrt_pbe_valid);
      assert(HEAP_LIVE() == 1);
      hk_DestroyImageView(device, vh, NULL);
      assert(HEAP_LIVE() == 0);
      hk_DestroyImage(device, img_h, NULL);
   }

   /* 4. DEPTH_STENCIL_ATTACHMENT-only view: 0 heap slots. */
   {
      VkImageCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_D32_SFLOAT,
         .extent = {256, 256, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
      };
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      img->planes[0].addr = base_addr;

      VkImageViewCreateInfo vi = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = img_h,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_D32_SFLOAT,
         .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
      };
      VkImageView vh = VK_NULL_HANDLE;
      assert(hk_CreateImageView(device, &vi, NULL, &vh) == VK_SUCCESS);
      struct hk_image_view *v = hk_image_view_from_handle(vh);
      assert(v->planes[0].sampled_heap_index == 0);
      assert(v->planes[0].storage_heap_index == 0);
      assert(v->planes[0].emrt_read_heap_index == 0);
      assert(HEAP_LIVE() == 0);
      hk_DestroyImageView(device, vh, NULL);
      hk_DestroyImage(device, img_h, NULL);
   }

   /* 5. DEPTH_STENCIL_ATTACHMENT | TRANSFER_DST views: 0 heap slots, no color/
    * eMRT descriptors or raw32 BG, and zero EMRT index in opaque capture data;
    * driver-internal COLOR_ATTACHMENT view still packs EOT PBE for meta ops. */
   {
      VkImageCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_D32_SFLOAT,
         .extent = {256, 256, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      };
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      img->planes[0].addr = base_addr;
      assert(img->app_attachment);
      assert(img->vk.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);

      VkImageViewCreateInfo vi = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = img_h,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_D32_SFLOAT,
         .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
      };
      VkImageView vh = VK_NULL_HANDLE;
      assert(hk_CreateImageView(device, &vi, NULL, &vh) == VK_SUCCESS);
      struct hk_image_view *v = hk_image_view_from_handle(vh);
      assert(v->planes[0].sampled_heap_index == 0);
      assert(v->planes[0].storage_heap_index == 0);
      assert(v->planes[0].input_heap_index == 0);
      assert(v->planes[0].emrt_read_heap_index == 0);
      assert(!v->planes[0].eot_pbe_valid);
      assert(!v->planes[0].layered_eot_pbe_valid);
      assert(!v->planes[0].emrt_pbe_valid);
      assert(!v->planes[0].background_raw32);
      assert(HEAP_LIVE() == 0);

      struct hk_image_view_capture capture = {0};
      const VkImageViewCaptureDescriptorDataInfoEXT cap_info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CAPTURE_DESCRIPTOR_DATA_INFO_EXT,
         .imageView = vh,
      };
      assert(hk_GetImageViewOpaqueCaptureDescriptorDataEXT(
                device, &cap_info, &capture) == VK_SUCCESS);
      assert(capture.index[0][HK_VIEW_HEAP_EMRT_READ] == 0);
      hk_DestroyImageView(device, vh, NULL);

      /* Driver-internal COLOR_ATTACHMENT view on the same D/S TRANSFER_DST
       * image still packs EOT PBE for internal meta clears/blits. */
      VkImageViewUsageCreateInfo meta_u = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      };
      vi.pNext = &meta_u;
      vi.flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA;
      assert(hk_CreateImageView(device, &vi, NULL, &vh) == VK_SUCCESS);
      v = hk_image_view_from_handle(vh);
      assert(v->planes[0].eot_pbe_valid);
      assert(v->planes[0].layered_eot_pbe_valid);
      hk_DestroyImageView(device, vh, NULL);
      assert(HEAP_LIVE() == 0);
      hk_DestroyImage(device, img_h, NULL);
   }

   /* 6. Split D32_SFLOAT_S8_UINT DEPTH_STENCIL_ATTACHMENT | TRANSFER_DST:
    * neither depth nor stencil non-internal view reserves EMRT/color state. */
   {
      VkImageCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
         .extent = {256, 256, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      };
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      img->planes[0].addr = base_addr;
      img->planes[1].addr = base_addr + UINT64_C(0x100000);

      const VkImageAspectFlags aspects[] = {
         VK_IMAGE_ASPECT_DEPTH_BIT,
         VK_IMAGE_ASPECT_STENCIL_BIT,
      };
      for (unsigned a = 0; a < ARRAY_SIZE(aspects); ++a) {
         VkImageViewCreateInfo vi = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = img_h,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
            .subresourceRange = {aspects[a], 0, 1, 0, 1},
         };
         VkImageView vh = VK_NULL_HANDLE;
         assert(hk_CreateImageView(device, &vi, NULL, &vh) == VK_SUCCESS);
         struct hk_image_view *v = hk_image_view_from_handle(vh);
         assert(v->planes[0].emrt_read_heap_index == 0);
         assert(!v->planes[0].eot_pbe_valid);
         assert(!v->planes[0].layered_eot_pbe_valid);
         assert(!v->planes[0].emrt_pbe_valid);
         assert(!v->planes[0].background_raw32);
         assert(HEAP_LIVE() == 0);
         hk_DestroyImageView(device, vh, NULL);
      }
      hk_DestroyImage(device, img_h, NULL);
   }

#undef HEAP_LIVE

   free(dev->sampled_images.available.words);
   free(dev->sampled_images.replay.words);
   free(heap);
   simple_mtx_destroy(&dev->sampled_images.mutex);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&instance.vk.base);
   pdev->vk.instance = NULL;
   free(dev);
}

int
main(void)
{
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   assert(pdev);
   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.properties.maxImageDimension3D = 2048;
   pdev->vk.properties.framebufferColorSampleCounts = 1 | 2 | 4;
   pdev->vk.properties.framebufferDepthSampleCounts = 1 | 2 | 4;
   pdev->vk.properties.framebufferStencilSampleCounts = 1 | 2 | 4;

   /* Native AGX3B/Gen9 (G15G/G15S/G15C/G16G/G17P) and every HAL300/Gen10 SKU
    * (M5 G17G/S/C/D and M6 G18G) compress normal 2D colour render targets and
    * drop compression when ATTACHMENT_FEEDBACK_LOOP_BIT_EXT is present. */
   const struct {
      enum agx_chip chip;
      bool expect_feedback_disables;
   } cases[] = {
      { AGX_CHIP_G15G, true },
      { AGX_CHIP_G15S, true },
      { AGX_CHIP_G15C, true },
      { AGX_CHIP_G16G, true },
      { AGX_CHIP_G17P, true },
      { AGX_CHIP_G17G, true },
      { AGX_CHIP_G17S, true },
      { AGX_CHIP_G17C, true },
      { AGX_CHIP_G17D, true },
      { AGX_CHIP_G18G, true },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      pdev->dev.chip = cases[i].chip;
      pdev->dev.debug = 0;
      pdev->dev.params.features = 0;
      assert(query_feedback_disables_color_compression(pdev) ==
             cases[i].expect_feedback_disables);
      check_interchange_modifiers(pdev);
      check_r11g11b10_eot_class(&pdev->dev);
      if (agx_chip_native_agx3(pdev->dev.chip))
         check_image_creation(pdev);
      if (agx_chip_native_g15(pdev->dev.chip)) {
         pdev->dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
         check_image_creation(pdev);
         check_hal200_format_and_modifier_contracts(pdev);
         pdev->dev.params.features = 0;
      }
      if (hk_chip_shared_compression_supported(pdev->dev.chip)) {
         check_m5_layered_storage_compression(pdev);
         check_m5_r11_mipmapped_layered_storage(pdev);
         check_m5_image_creation(pdev);
      }
      check_hal200_format_and_modifier_contracts(pdev);
   }

   /* Disabling compression disables the contract query, shared modifier, and
    * Interchange on HAL200 and M5 alike. */
   const enum agx_chip nocompress_chips[] = {
      AGX_CHIP_G15G,
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G17C,
      AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(nocompress_chips); ++i) {
      pdev->dev.chip = nocompress_chips[i];
      pdev->dev.debug = AGX_DBG_NOCOMPRESS;
      assert(!query_feedback_disables_color_compression(pdev));
      check_interchange_modifiers(pdev);
      check_hal200_format_and_modifier_contracts(pdev);
      if (hk_chip_shared_compression_supported(pdev->dev.chip))
         check_m5_r11_mipmapped_layered_storage(pdev);
   }

   /* Compute-only devices refuse all compressed allocations and compressed DRM
    * format modifiers across AGX2, AGX3, M5, and G18G. */
   const enum agx_chip compute_only_chips[] = {
      AGX_CHIP_G14G,
      AGX_CHIP_G15G,
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(compute_only_chips); ++i) {
      pdev->dev.chip = compute_only_chips[i];
      pdev->dev.debug = 0;
      pdev->dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_ONLY;
      assert(!query_feedback_disables_color_compression(pdev));
      assert(!hk_can_compress_format(&pdev->dev, VK_FORMAT_R8G8B8A8_UNORM));
      assert(!hk_can_compress_format(&pdev->dev, VK_FORMAT_D32_SFLOAT));
      check_interchange_modifiers(pdev);

      struct hk_instance instance = {0};
      vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
      instance.vk.base.client_visible = true;
      list_inithead(&instance.vk.debug_utils.callbacks);
      list_inithead(&instance.vk.debug_report.callbacks);
      pdev->vk.instance = &instance.vk;
      struct hk_device *dev = calloc(1, sizeof(*dev));
      assert(dev);
      dev->vk.physical = &pdev->vk;
      dev->vk.alloc = *vk_default_allocator();
      dev->dev = pdev->dev;
      vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
      VkDevice device = hk_device_to_handle(dev);

      const VkSampleCountFlagBits sample_cases[] = {
         VK_SAMPLE_COUNT_1_BIT,
         VK_SAMPLE_COUNT_2_BIT,
         VK_SAMPLE_COUNT_4_BIT,
         VK_SAMPLE_COUNT_8_BIT,
      };
      const VkFormat format_cases[] = {
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_R16G16B16A16_SFLOAT,
         VK_FORMAT_R32G32B32A32_SFLOAT,
         VK_FORMAT_D32_SFLOAT,
         VK_FORMAT_D32_SFLOAT_S8_UINT,
      };
      for (unsigned f = 0; f < ARRAY_SIZE(format_cases); ++f) {
         const bool ds = vk_format_is_depth_or_stencil(format_cases[f]);
         for (unsigned s = 0; s < ARRAY_SIZE(sample_cases); ++s) {
            if (sample_cases[s] == VK_SAMPLE_COUNT_8_BIT &&
                !agx_chip_g17_m5(dev->dev.chip))
               continue;
            VkImageCreateInfo info = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
               .imageType = VK_IMAGE_TYPE_2D,
               .format = format_cases[f],
               .extent = { 64, 64, 1 },
               .mipLevels = 1,
               .arrayLayers = 1,
               .samples = sample_cases[s],
               .tiling = VK_IMAGE_TILING_OPTIMAL,
               .usage = (ds ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                            : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                        VK_IMAGE_USAGE_SAMPLED_BIT,
            };
            VkImage img = VK_NULL_HANDLE;
            assert(hk_CreateImage(device, &info, NULL, &img) == VK_SUCCESS);
            struct hk_image *himg = hk_image_from_handle(img);
            for (unsigned p = 0; p < himg->plane_count; ++p)
               assert(!himg->planes[p].layout.compressed);
            hk_DestroyImage(device, img, NULL);
         }
      }

      /* Explicit compressed DRM modifier import/creation is refused. */
      VkSubresourceLayout mod_layout = { .rowPitch = 64 * 4 };
      VkImageDrmFormatModifierExplicitCreateInfoEXT mod_explicit = {
         .sType =
            VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
         .drmFormatModifier = DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED,
         .drmFormatModifierPlaneCount = 1,
         .pPlaneLayouts = &mod_layout,
      };
      VkImageCreateInfo mod_info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .pNext = &mod_explicit,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .extent = { 64, 64, 1 },
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
         .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      };
      VkImage rejected = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &mod_info, NULL, &rejected) ==
             VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT);

      mod_explicit.drmFormatModifier = DRM_FORMAT_MOD_APPLE_INTERCHANGE;
      assert(hk_CreateImage(device, &mod_info, NULL, &rejected) ==
             VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT);

      vk_object_base_finish(&dev->vk.base);
      vk_object_base_finish(&instance.vk.base);
      pdev->vk.instance = NULL;
      free(dev);
   }
   pdev->dev.params.features = 0;

   /* Multi-die GPUs keep storage images uncompressed so coherent storage
    * accesses can address texels directly in device memory, while keeping
    * non-storage color attachments compressed. */
   {
      pdev->dev.chip = AGX_CHIP_G17D;
      pdev->dev.debug = 0;
      pdev->dev.params.features = 0;
      pdev->dev.params.num_dies = 2;

      struct hk_instance instance = {0};
      vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
      instance.vk.base.client_visible = true;
      list_inithead(&instance.vk.debug_utils.callbacks);
      list_inithead(&instance.vk.debug_report.callbacks);
      pdev->vk.instance = &instance.vk;
      struct hk_device *dev = calloc(1, sizeof(*dev));
      assert(dev);
      dev->vk.physical = &pdev->vk;
      dev->vk.alloc = *vk_default_allocator();
      dev->dev = pdev->dev;
      vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
      VkDevice device = hk_device_to_handle(dev);

      VkImageCreateInfo storage_info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R16_SFLOAT,
         .extent = { 64, 64, 1 },
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      };
      VkImage storage_img = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &storage_info, NULL, &storage_img) ==
             VK_SUCCESS);
      assert(!hk_image_from_handle(storage_img)->planes[0].layout.compressed);
      hk_DestroyImage(device, storage_img, NULL);

      /* Mutable 4-byte storage images can be viewed as R32_UINT, so they stay
       * uncompressed on multi-die GPUs. */
      VkImageCreateInfo mutable_storage_info = storage_info;
      mutable_storage_info.format = VK_FORMAT_R8G8B8A8_UNORM;
      mutable_storage_info.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
      VkImage mutable_img = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &mutable_storage_info, NULL,
                            &mutable_img) == VK_SUCCESS);
      assert(!hk_image_from_handle(mutable_img)->planes[0].layout.compressed);
      hk_DestroyImage(device, mutable_img, NULL);

      /* Non-mutable storage images whose format never takes the coherent memory
       * path (e.g. R8G8B8A8_UNORM, B10G11R11_UFLOAT_PACK32) keep compression. */
      VkImageCreateInfo rgba8_storage_info = storage_info;
      rgba8_storage_info.format = VK_FORMAT_R8G8B8A8_UNORM;
      VkImage rgba8_img = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &rgba8_storage_info, NULL, &rgba8_img) ==
             VK_SUCCESS);
      assert(hk_image_from_handle(rgba8_img)->planes[0].layout.compressed);
      hk_DestroyImage(device, rgba8_img, NULL);

      VkImageCreateInfo r11g11b10_storage_info = storage_info;
      r11g11b10_storage_info.format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
      VkImage r11g11b10_img = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &r11g11b10_storage_info, NULL,
                            &r11g11b10_img) == VK_SUCCESS);
      assert(hk_image_from_handle(r11g11b10_img)->planes[0].layout.compressed);
      hk_DestroyImage(device, r11g11b10_img, NULL);

      /* Mutable storage images with a format list excluding memory-path formats
       * (such as typeless RGBA8 UNORM/SRGB) keep compression; listing R32_UINT
       * disables it. */
      const VkFormat rgba8_views[] = {
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_R8G8B8A8_SRGB,
      };
      VkImageFormatListCreateInfo rgba8_list = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
         .viewFormatCount = ARRAY_SIZE(rgba8_views),
         .pViewFormats = rgba8_views,
      };
      VkImageCreateInfo list_ok_info = mutable_storage_info;
      list_ok_info.pNext = &rgba8_list;
      VkImage list_ok_img = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &list_ok_info, NULL, &list_ok_img) ==
             VK_SUCCESS);
      assert(hk_image_from_handle(list_ok_img)->planes[0].layout.compressed);
      hk_DestroyImage(device, list_ok_img, NULL);

      const VkFormat r32_views[] = {
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_R32_UINT,
      };
      VkImageFormatListCreateInfo r32_list = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
         .viewFormatCount = ARRAY_SIZE(r32_views),
         .pViewFormats = r32_views,
      };
      VkImageCreateInfo list_coh_info = mutable_storage_info;
      list_coh_info.pNext = &r32_list;
      VkImage list_coh_img = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &list_coh_info, NULL, &list_coh_img) ==
             VK_SUCCESS);
      assert(!hk_image_from_handle(list_coh_img)->planes[0].layout.compressed);
      hk_DestroyImage(device, list_coh_img, NULL);

      VkImageCreateInfo color_info = storage_info;
      color_info.format = VK_FORMAT_R8G8B8A8_UNORM;
      color_info.usage =
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      VkImage color_img = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &color_info, NULL, &color_img) ==
             VK_SUCCESS);
      assert(hk_image_from_handle(color_img)->planes[0].layout.compressed);
      hk_DestroyImage(device, color_img, NULL);

      vk_object_base_finish(&dev->vk.base);
      vk_object_base_finish(&instance.vk.base);
      pdev->vk.instance = NULL;
      free(dev);
      pdev->dev.params.num_dies = 0;
   }

   /* AGX2 (M1/M2) compresses private single-sample 2D B10G11R11_UFLOAT_PACK32
    * targets (single-layer, array, cube, mipmapped) via the bit-exact
    * compressed R11 transfer path, while keeping 3D, MSAA, storage, host
    * transfer, external/shared, mutable incompatible views, modifier queries,
    * and E5B9G9R9_UFLOAT_PACK32 uncompressed. */
   {
      const enum agx_chip agx2_chips[] = {AGX_CHIP_G13G, AGX_CHIP_G14G};
      for (unsigned ci = 0; ci < ARRAY_SIZE(agx2_chips); ++ci) {
         pdev->dev.chip = agx2_chips[ci];
         pdev->dev.debug = 0;
         pdev->dev.params.features = 0;
         pdev->dev.params.num_dies = 1;

         assert(!hk_can_compress_format(&pdev->dev,
                                        VK_FORMAT_B10G11R11_UFLOAT_PACK32));
         assert(!hk_can_compress_format(&pdev->dev,
                                        VK_FORMAT_E5B9G9R9_UFLOAT_PACK32));

         struct hk_instance instance = {0};
         vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
         instance.vk.base.client_visible = true;
         list_inithead(&instance.vk.debug_utils.callbacks);
         list_inithead(&instance.vk.debug_report.callbacks);
         pdev->vk.instance = &instance.vk;
         struct hk_device *dev = calloc(1, sizeof(*dev));
         assert(dev);
         dev->vk.physical = &pdev->vk;
         dev->vk.alloc = *vk_default_allocator();
         dev->dev = pdev->dev;
         vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
         VkDevice device = hk_device_to_handle(dev);

         VkImageCreateInfo base = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_B10G11R11_UFLOAT_PACK32,
            .extent = {256, 256, 1},
            .mipLevels = 5,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT |
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT,
         };

         VkImage img = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &base, NULL, &img) == VK_SUCCESS);
         assert(hk_image_from_handle(img)->planes[0].layout.compressed);
         hk_DestroyImage(device, img, NULL);

         /* 2D array and cubemap compress. */
         VkImageCreateInfo arr = base;
         arr.arrayLayers = 6;
         arr.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
         assert(hk_CreateImage(device, &arr, NULL, &img) == VK_SUCCESS);
         assert(hk_image_from_handle(img)->planes[0].layout.compressed);
         hk_DestroyImage(device, img, NULL);

         /* Negative controls: 3D, MSAA, storage, host transfer, external,
          * mutable without compatible list, and RGB9E5 stay uncompressed. */
         VkImageCreateInfo neg = base;
         neg.imageType = VK_IMAGE_TYPE_3D;
         neg.extent.depth = 4;
         neg.mipLevels = 1;
         assert(hk_CreateImage(device, &neg, NULL, &img) == VK_SUCCESS);
         assert(!hk_image_from_handle(img)->planes[0].layout.compressed);
         hk_DestroyImage(device, img, NULL);

         neg = base;
         neg.samples = VK_SAMPLE_COUNT_4_BIT;
         neg.mipLevels = 1;
         assert(hk_CreateImage(device, &neg, NULL, &img) == VK_SUCCESS);
         assert(!hk_image_from_handle(img)->planes[0].layout.compressed);
         hk_DestroyImage(device, img, NULL);

         neg = base;
         neg.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
         assert(hk_CreateImage(device, &neg, NULL, &img) == VK_SUCCESS);
         assert(!hk_image_from_handle(img)->planes[0].layout.compressed);
         hk_DestroyImage(device, img, NULL);

         neg = base;
         neg.usage |= VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT;
         assert(hk_CreateImage(device, &neg, NULL, &img) == VK_SUCCESS);
         assert(!hk_image_from_handle(img)->planes[0].layout.compressed);
         hk_DestroyImage(device, img, NULL);

         VkExternalMemoryImageCreateInfo ext = {
            .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
            .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
         };
         neg = base;
         neg.pNext = &ext;
         assert(hk_CreateImage(device, &neg, NULL, &img) == VK_SUCCESS);
         assert(!hk_image_from_handle(img)->planes[0].layout.compressed);
         hk_DestroyImage(device, img, NULL);

         neg = base;
         neg.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
         assert(hk_CreateImage(device, &neg, NULL, &img) == VK_SUCCESS);
         assert(!hk_image_from_handle(img)->planes[0].layout.compressed);
         hk_DestroyImage(device, img, NULL);

         const VkFormat r11_and_r32u[] = {
            VK_FORMAT_B10G11R11_UFLOAT_PACK32,
            VK_FORMAT_R32_UINT,
         };
         VkImageFormatListCreateInfo r11_alias_list = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
            .viewFormatCount = ARRAY_SIZE(r11_and_r32u),
            .pViewFormats = r11_and_r32u,
         };
         neg = base;
         neg.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
         neg.pNext = &r11_alias_list;
         assert(hk_CreateImage(device, &neg, NULL, &img) == VK_SUCCESS);
         assert(!hk_image_from_handle(img)->planes[0].layout.compressed);
         hk_DestroyImage(device, img, NULL);

         const VkFormat r11_only[] = {
            VK_FORMAT_B10G11R11_UFLOAT_PACK32,
         };
         VkImageFormatListCreateInfo r11_only_list = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
            .viewFormatCount = ARRAY_SIZE(r11_only),
            .pViewFormats = r11_only,
         };
         VkImageCreateInfo mut_ok = base;
         mut_ok.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
         mut_ok.pNext = &r11_only_list;
         assert(hk_CreateImage(device, &mut_ok, NULL, &img) == VK_SUCCESS);
         assert(hk_image_from_handle(img)->planes[0].layout.compressed);
         hk_DestroyImage(device, img, NULL);

         neg = base;
         neg.format = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
         neg.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT;
         assert(hk_CreateImage(device, &neg, NULL, &img) == VK_SUCCESS);
         assert(!hk_image_from_handle(img)->planes[0].layout.compressed);
         hk_DestroyImage(device, img, NULL);

         vk_object_base_finish(&dev->vk.base);
         vk_object_base_finish(&instance.vk.base);
         pdev->vk.instance = NULL;
         free(dev);
      }
      pdev->dev.params.num_dies = 0;
   }

   check_image_view_usage_gated_descs(pdev);

   /* VK_EXT_image_drm_format_modifier contract across M1-M5:
    * - Excluded formats (3-component NPOT, block-compressed, packed 4:2:2
    *   YCbCr) must advertise 0 DRM format modifiers.
    * - R32_UINT keeps STORAGE_IMAGE_ATOMIC_BIT on GPU_TILED (not LINEAR).
    * - ImageFormatProperties2 enforces per-modifier features and linear
    *   maxMipLevels=1 / maxArrayLayers=1, rejecting linear depth/stencil and
    *   unknown/missing modifiers.
    * - hk_CreateImage rejects unsupported modifiers and invalid linear
    *   mip/MSAA shapes cleanly instead of aborting inside AIL layout creation.
    */
   {
      const enum agx_chip chips[] = {
         AGX_CHIP_G13G, AGX_CHIP_G14G, AGX_CHIP_G15G, AGX_CHIP_G16G,
         AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G,
      };
      const VkFormat excluded_formats[] = {
         VK_FORMAT_R8G8B8_UNORM,
         VK_FORMAT_B8G8R8_UNORM,
         VK_FORMAT_R16G16B16_SFLOAT,
         VK_FORMAT_R32G32B32_SFLOAT,
         VK_FORMAT_BC7_UNORM_BLOCK,
         VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK,
         VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
         VK_FORMAT_G8B8G8R8_422_UNORM,
      };
      const VkFormat ds_formats[] = {
         VK_FORMAT_D32_SFLOAT,
         VK_FORMAT_D16_UNORM,
         VK_FORMAT_S8_UINT,
         VK_FORMAT_D32_SFLOAT_S8_UINT,
      };
      unsigned failures = 0;

      for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
         pdev->dev.chip = chips[ci];
         pdev->dev.debug = 0;
         pdev->dev.params.features = 0;
         pdev->dev.params.num_dies = 1;
         VkPhysicalDevice phys = hk_physical_device_to_handle(pdev);

         for (unsigned fi = 0; fi < ARRAY_SIZE(excluded_formats); ++fi) {
            VkDrmFormatModifierPropertiesEXT mods1[8];
            VkDrmFormatModifierPropertiesListEXT list1 = {
               .sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT,
               .drmFormatModifierCount = ARRAY_SIZE(mods1),
               .pDrmFormatModifierProperties = mods1,
            };
            VkDrmFormatModifierProperties2EXT mods2[8];
            VkDrmFormatModifierPropertiesList2EXT list2 = {
               .sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_2_EXT,
               .pNext = &list1,
               .drmFormatModifierCount = ARRAY_SIZE(mods2),
               .pDrmFormatModifierProperties = mods2,
            };
            VkFormatProperties2 props = {
               .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
               .pNext = &list2,
            };
            hk_GetPhysicalDeviceFormatProperties2(phys, excluded_formats[fi],
                                                  &props);
            if (list1.drmFormatModifierCount != 0 ||
                list2.drmFormatModifierCount != 0) {
               fprintf(stderr,
                       "FAIL [chip=%d fmt=%d]: advertised %u/%u DRM format "
                       "modifiers for modifier-unsupported format\n",
                       chips[ci], excluded_formats[fi],
                       list1.drmFormatModifierCount,
                       list2.drmFormatModifierCount);
               failures++;
            }
         }

         /* Positive control: R32_UINT GPU_TILED retains image atomics,
          * whereas DRM_FORMAT_MOD_LINEAR omits them. */
         {
            VkDrmFormatModifierProperties2EXT mods2[8];
            VkDrmFormatModifierPropertiesList2EXT list2 = {
               .sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_2_EXT,
               .drmFormatModifierCount = ARRAY_SIZE(mods2),
               .pDrmFormatModifierProperties = mods2,
            };
            VkFormatProperties2 props = {
               .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
               .pNext = &list2,
            };
            hk_GetPhysicalDeviceFormatProperties2(phys, VK_FORMAT_R32_UINT,
                                                  &props);
            bool saw_tiled_atomic = false, saw_linear = false;
            for (uint32_t m = 0; m < list2.drmFormatModifierCount; ++m) {
               if (mods2[m].drmFormatModifier == DRM_FORMAT_MOD_APPLE_GPU_TILED) {
                  if (mods2[m].drmFormatModifierTilingFeatures &
                      VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT)
                     saw_tiled_atomic = true;
               } else if (mods2[m].drmFormatModifier == DRM_FORMAT_MOD_LINEAR) {
                  saw_linear = true;
                  assert(!(mods2[m].drmFormatModifierTilingFeatures &
                           VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT));
               }
            }
            assert(saw_tiled_atomic && saw_linear);
         }

         for (unsigned di = 0; di < ARRAY_SIZE(ds_formats); ++di) {
            VkPhysicalDeviceImageDrmFormatModifierInfoEXT mod_info = {
               .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
               .drmFormatModifier = DRM_FORMAT_MOD_LINEAR,
               .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            };
            VkPhysicalDeviceImageFormatInfo2 info = {
               .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
               .pNext = &mod_info,
               .format = ds_formats[di],
               .type = VK_IMAGE_TYPE_2D,
               .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
               .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
            };
            VkImageFormatProperties2 out = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
            };
            VkResult res =
               hk_GetPhysicalDeviceImageFormatProperties2(phys, &info, &out);
            if (res != VK_ERROR_FORMAT_NOT_SUPPORTED) {
               fprintf(stderr,
                       "FAIL [chip=%d ds_fmt=%d]: DRM_FORMAT_MOD_LINEAR "
                       "returned %d (maxMipLevels=%u maxArrayLayers=%u)\n",
                       chips[ci], ds_formats[di], res,
                       out.imageFormatProperties.maxMipLevels,
                       out.imageFormatProperties.maxArrayLayers);
               failures++;
            }

            mod_info.drmFormatModifier = DRM_FORMAT_MOD_APPLE_GPU_TILED;
            res = hk_GetPhysicalDeviceImageFormatProperties2(phys, &info, &out);
            assert(res == VK_SUCCESS);
         }

         /* Linear DRM modifier must report maxMipLevels=1, maxArrayLayers=1. */
         {
            VkPhysicalDeviceImageDrmFormatModifierInfoEXT mod_info = {
               .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
               .drmFormatModifier = DRM_FORMAT_MOD_LINEAR,
               .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            };
            VkPhysicalDeviceImageFormatInfo2 info = {
               .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
               .pNext = &mod_info,
               .format = VK_FORMAT_R8G8B8A8_UNORM,
               .type = VK_IMAGE_TYPE_2D,
               .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
               .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
            };
            VkImageFormatProperties2 out = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
            };
            VkResult res =
               hk_GetPhysicalDeviceImageFormatProperties2(phys, &info, &out);
            if (res != VK_SUCCESS ||
                out.imageFormatProperties.maxMipLevels != 1 ||
                out.imageFormatProperties.maxArrayLayers != 1 ||
                out.imageFormatProperties.sampleCounts != VK_SAMPLE_COUNT_1_BIT) {
               fprintf(stderr,
                       "FAIL [chip=%d RGBA8 LINEAR mod]: res=%d maxMipLevels=%u "
                       "maxArrayLayers=%u sampleCounts=0x%x\n",
                       chips[ci], res, out.imageFormatProperties.maxMipLevels,
                       out.imageFormatProperties.maxArrayLayers,
                       out.imageFormatProperties.sampleCounts);
               failures++;
            }

            /* Unknown modifier must return VK_ERROR_FORMAT_NOT_SUPPORTED. */
            mod_info.drmFormatModifier = UINT64_C(0xdeadbeef);
            res = hk_GetPhysicalDeviceImageFormatProperties2(phys, &info, &out);
            if (res != VK_ERROR_FORMAT_NOT_SUPPORTED) {
               fprintf(stderr,
                       "FAIL [chip=%d RGBA8 unknown mod]: returned %d instead "
                       "of VK_ERROR_FORMAT_NOT_SUPPORTED\n",
                       chips[ci], res);
               failures++;
            }

            /* Missing modifier info struct must fail cleanly. */
            info.pNext = NULL;
            res = hk_GetPhysicalDeviceImageFormatProperties2(phys, &info, &out);
            if (res != VK_ERROR_FORMAT_NOT_SUPPORTED) {
               fprintf(stderr,
                       "FAIL [chip=%d RGBA8 missing mod info]: returned %d\n",
                       chips[ci], res);
               failures++;
            }
         }
      }

      /* vkCreateImage guards on G17P (AGX3): must return an error instead of
       * aborting inside AIL on 3-component NPOT or mipmapped/MSAA linear. */
      pdev->dev.chip = AGX_CHIP_G17P;
      pdev->dev.debug = 0;
      pdev->dev.params.features = 0;
      pdev->dev.params.num_dies = 1;

      struct hk_instance *inst = calloc(1, sizeof(*inst));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      assert(inst && dev);
      vk_object_base_init(NULL, &inst->vk.base, VK_OBJECT_TYPE_INSTANCE);
      inst->vk.base.client_visible = true;
      list_inithead(&inst->vk.debug_utils.callbacks);
      list_inithead(&inst->vk.debug_report.callbacks);
      pdev->vk.instance = &inst->vk;
      dev->vk.physical = &pdev->vk;
      dev->vk.alloc = *vk_default_allocator();
      dev->dev = pdev->dev;
      vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
      VkDevice device = hk_device_to_handle(dev);

      VkSubresourceLayout plane0 = {.offset = 0, .size = 0, .rowPitch = 256};
      VkImageDrmFormatModifierExplicitCreateInfoEXT exp_tiled = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
         .drmFormatModifier = DRM_FORMAT_MOD_APPLE_GPU_TILED,
         .drmFormatModifierPlaneCount = 1,
         .pPlaneLayouts = &plane0,
      };
      VkImageCreateInfo ci_rgb_exp = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .pNext = &exp_tiled,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R8G8B8_UNORM,
         .extent = {64, 64, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
         .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
      };
      VkImage img = VK_NULL_HANDLE;
      VkResult res = hk_CreateImage(device, &ci_rgb_exp, NULL, &img);
      assert(res == VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT);
      assert(img == VK_NULL_HANDLE);

      const uint64_t tiled_only[] = {DRM_FORMAT_MOD_APPLE_GPU_TILED};
      VkImageDrmFormatModifierListCreateInfoEXT list_tiled = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
         .drmFormatModifierCount = ARRAY_SIZE(tiled_only),
         .pDrmFormatModifiers = tiled_only,
      };
      VkImageCreateInfo ci_rgb_list = ci_rgb_exp;
      ci_rgb_list.pNext = &list_tiled;
      res = hk_CreateImage(device, &ci_rgb_list, NULL, &img);
      assert(res != VK_SUCCESS && img == VK_NULL_HANDLE);

      VkImageDrmFormatModifierExplicitCreateInfoEXT exp_linear = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
         .drmFormatModifier = DRM_FORMAT_MOD_LINEAR,
         .drmFormatModifierPlaneCount = 1,
         .pPlaneLayouts = &plane0,
      };
      VkImageCreateInfo ci_lin_mip = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .pNext = &exp_linear,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .extent = {64, 64, 1},
         .mipLevels = 2,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
         .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
      };
      res = hk_CreateImage(device, &ci_lin_mip, NULL, &img);
      assert(res == VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT);
      assert(img == VK_NULL_HANDLE);

      const uint64_t linear_only[] = {DRM_FORMAT_MOD_LINEAR};
      VkImageDrmFormatModifierListCreateInfoEXT list_linear = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
         .drmFormatModifierCount = ARRAY_SIZE(linear_only),
         .pDrmFormatModifiers = linear_only,
      };
      VkImageCreateInfo ci_lin_mip_list = ci_lin_mip;
      ci_lin_mip_list.pNext = &list_linear;
      res = hk_CreateImage(device, &ci_lin_mip_list, NULL, &img);
      assert(res != VK_SUCCESS && img == VK_NULL_HANDLE);

      VkImageCreateInfo ci_lin_msaa = ci_lin_mip;
      ci_lin_msaa.mipLevels = 1;
      ci_lin_msaa.samples = VK_SAMPLE_COUNT_4_BIT;
      res = hk_CreateImage(device, &ci_lin_msaa, NULL, &img);
      assert(res == VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT);
      assert(img == VK_NULL_HANDLE);

      VkImageDrmFormatModifierExplicitCreateInfoEXT exp_unknown = exp_linear;
      exp_unknown.drmFormatModifier = UINT64_C(0xdeadbeef);
      VkImageCreateInfo ci_unknown = ci_lin_mip;
      ci_unknown.mipLevels = 1;
      ci_unknown.pNext = &exp_unknown;
      res = hk_CreateImage(device, &ci_unknown, NULL, &img);
      assert(res == VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT);
      assert(img == VK_NULL_HANDLE);

      /* Mipmapped modifier list with LINEAR + GPU_TILED selects GPU_TILED. */
      const uint64_t linear_and_tiled[] = {
         DRM_FORMAT_MOD_LINEAR,
         DRM_FORMAT_MOD_APPLE_GPU_TILED,
      };
      VkImageDrmFormatModifierListCreateInfoEXT list_both = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
         .drmFormatModifierCount = ARRAY_SIZE(linear_and_tiled),
         .pDrmFormatModifiers = linear_and_tiled,
      };
      VkImageCreateInfo ci_mip_both = ci_lin_mip;
      ci_mip_both.pNext = &list_both;
      res = hk_CreateImage(device, &ci_mip_both, NULL, &img);
      assert(res == VK_SUCCESS && img != VK_NULL_HANDLE);
      assert(hk_image_from_handle(img)->vk.drm_format_mod ==
             DRM_FORMAT_MOD_APPLE_GPU_TILED);
      hk_DestroyImage(device, img, NULL);

      vk_object_base_finish(&dev->vk.base);
      vk_object_base_finish(&inst->vk.base);
      pdev->vk.instance = NULL;
      free(dev);
      free(inst);

      assert(failures == 0);
   }

   free(pdev);
   return 0;
}
