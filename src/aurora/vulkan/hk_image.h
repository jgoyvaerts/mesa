/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "aurora/layout/layout.h"
#include "aurora/lib/agx_bg_eot_key.h"
#include "aurora/lib/agx_depth_bias.h"
#include "aurora/lib/agx_device_aurora.h"
#include "vulkan/vulkan_core.h"

#include "hk_device.h"
#include "hk_private.h"

#include "vk_format.h"
#include "vk_image.h"
#include "util/list.h"
#include "util/rb_tree.h"

/* Because small images can end up with an array_stride_B that is less than
 * the sparse block size (in bytes), we have to set SINGLE_MIPTAIL_BIT when
 * advertising sparse properties to the client.  This means that we get one
 * single memory range for the miptail of the image.  For large images with
 * mipTailStartLod > 0, we have to deal with the array stride ourselves.
 *
 * We do this by returning HK_MIP_TAIL_START_OFFSET as the image's
 * imageMipTailOffset.  We can then detect anything with that address as
 * being part of the miptail and re-map it accordingly.  The Vulkan spec
 * explicitly allows for this.
 *
 * From the Vulkan 1.3.279 spec:
 *
 *    "When VK_SPARSE_MEMORY_BIND_METADATA_BIT is present, the resourceOffset
 *    must have been derived explicitly from the imageMipTailOffset in the
 *    sparse resource properties returned for the metadata aspect. By
 *    manipulating the value returned for imageMipTailOffset, the
 *    resourceOffset does not have to correlate directly to a device virtual
 *    address offset, and may instead be whatever value makes it easiest for
 *    the implementation to derive the correct device virtual address."
 */
#define HK_MIP_TAIL_START_OFFSET 0x6d74000000000000UL

struct hk_device_memory;
struct hk_image;
struct hk_physical_device;

struct hk_linear_alias_image_node {
   struct list_head link;
   struct uinterval_node node;
   uint64_t lo;
   uint64_t hi;
   struct hk_image *image;
   uint8_t slot;
   bool bounded;
};

static VkFormatFeatureFlags2
hk_get_image_plane_format_features(struct hk_physical_device *pdev,
                                   VkFormat vk_format, VkImageTiling tiling);

VkFormatFeatureFlags2
hk_get_image_format_features(struct hk_physical_device *pdevice,
                             VkFormat format, VkImageTiling tiling);

VkFormatFeatureFlags2
hk_get_drm_format_modifier_features(struct hk_physical_device *pdevice,
                                    VkFormat format, uint64_t mod);

/* An Apple Interchange plane (hk_ax03.c) for 10-bit AX03 (P010/P030,
 * R16/R16G16, 1280/640 B slots) or 8-bit AX12 (NV12, R8/R8G8, 1024/512 B
 * slots): the compressed payload and metadata in the memory binding, decoded
 * into the plane's linear layout at addr. */
struct hk_ax03_plane {
   bool enabled;
   bool uv;
   bool is_8bit;
   uint32_t cols, rows, meta_cols, meta_rows;
   uint32_t out_w, out_h;
   /* Payload region, then the metadata region right after it. */
   uint64_t data_size_B;
   uint64_t meta_size_B;
   /* DRM row pitch of the import, nominal: reported, never used. */
   uint64_t pitch_B;
   /* Bound address of the payload region, 0 while unbound. */
   uint64_t src_addr;
};

struct hk_image_plane {
   struct ail_layout layout;

   /* Byte offset of this DRM memory plane from the image memory binding. */
   uint64_t offset_B;
   uint64_t addr;
   struct agx_va *va;

   /* Bytes of that VA counted in hk_device::sparse_scratch_B. */
   uint64_t sparse_scratch_B;

   /* For host image copy: the memory bound to this plane and the plane's
    * offset in its BO. The copies go through the memory's copy mapping
    * (hk_image_plane_map()).
    */
   struct hk_device_memory *mem;
   uint64_t bo_offset_B;
   uint32_t rem;

   /* If the image has sparse residency, its residency is tracked in this
    * secondary page table. Otherwise, this map is NULL.
    */
   struct agx_bo *sparse_map;

   struct hk_ax03_plane ax03;

   /* The address texture descriptors give the sparse map: its own, or for
    * VK_EXT_descriptor_buffer capture/replay a mapping of it at an address
    * that replays (sparse_map_va). */
   uint64_t sparse_map_addr;
   struct agx_va *sparse_map_va;

   /* Single-VA sparse image plane tracked in dev->sparse_alias instead of
    * pinning HK_ALIAS_CAUSE_SPARSE unconditionally at creation. */
   bool sparse_alias_tracked;
   struct hk_sparse_va_table sparse_va_table;
   /* Exact page-range direct binding record in dev->sparse_alias when bound
    * directly to a VkDeviceMemory (!plane->va). */
   struct hk_sparse_direct_bind sparse_direct_bind;
};

/* VK_EXT_descriptor_buffer capture/replay data of an image: the VAs of a
 * sparse image's planes and residency maps (memory-bound planes take the
 * memory's address, which replays by itself). */
struct hk_image_capture {
   uint64_t plane_va[3];
   uint64_t sparse_map_va[3];
};

struct hk_image {
   struct vk_image vk;

   /** True if the planes are bound separately
    *
    * This is set based on VK_IMAGE_CREATE_DISJOINT_BIT
    */
   bool disjoint;

   uint8_t plane_count;
   struct hk_image_plane planes[3];

   /** True for a swapchain image and for an image bound to swapchain memory.
    *
    * Such memory can be aliased by other images only, never by a buffer, so
    * work reads what it holds only through an image.
    */
   bool swapchain_memory;

   /* True when the application requested COLOR_ATTACHMENT or
    * DEPTH_STENCIL_ATTACHMENT usage (before TRANSFER_DST adds COLOR_ATTACHMENT
    * internally for meta operations). */
   bool app_attachment;

   /* Atomic 0/1: 1 while this sparse image is tracked as read-only for
    * shader/attachment/host writes. Starts at 1 when the application's image
    * and stencil usages are a non-empty subset of
    * TRANSFER_SRC | TRANSFER_DST | SAMPLED (before hk_image_init() augments
    * vk.usage with internal meta bits), OR when sparse_lazy_storage_ro is true
    * (single-VA sparse image adding only STORAGE_BIT, until the first
    * application VK_DESCRIPTOR_TYPE_STORAGE_IMAGE descriptor is written).
    * While 1, TRANSFER_DST commands explicitly flush to memory
    * (hk_cmd_finish_sparse_ro_xfer_write()). */
   uint32_t sparse_ro_only;

   /* True when this single-VA sparse image requested STORAGE_BIT alongside
    * TRANSFER_SRC | TRANSFER_DST | SAMPLED (no attachment or host-transfer
    * usage) and starts in sparse_ro_only == 1 until the first application
    * VK_DESCRIPTOR_TYPE_STORAGE_IMAGE descriptor promotes its bound tiles via
    * hk_sparse_alias_promote_image_rw(). */
   bool sparse_lazy_storage_ro;

   /* True if this image is a linear shader image (VK_IMAGE_TILING_LINEAR or
    * linear DRM modifier with SAMPLED or STORAGE usage). */
   bool is_linear_shader_image;
   /* True if this linear shader image conservatively holds +1 on
    * dev->live_linear_image_buffer_aliases (sparse, external, or untracked
    * memory). */
   bool linear_alias_untracked;
   /* True while this image holds +1 on dev->live_3d_image_2d_view_compat or
    * dev->live_untracked_non2d_images. */
   bool tracked_3d_2d_compat;
   bool tracked_untracked_non2d;
   /* Per-plane (disjoint) or slot-0 (non-disjoint) private memory bindings for
    * linear-image/buffer alias tracking, guarded by hk_device::linear_alias_lock. */
   struct hk_device_memory *linear_alias_mems[3];
   struct hk_linear_alias_image_node linear_alias_nodes[3];

   /* An AX03 import (hk_ax03.c): the planes' addresses point into this
    * driver-owned shadow, which a queue family acquire decodes into. */
   bool ax03;
   struct agx_bo *ax03_shadow;

   /* Gen9/G17P lazy-decompressed COLOR_ATTACHMENT | STORAGE image: render
    * passes and sampled reads stay compressed; storage descriptors pack
    * uncompressed and decompress lazily on barrier/storage-shader use. */
   bool g17p_storage_decomp;
   /* The vk_zero_vram option is on. */
   bool zero_vram;
   /* vk_zero_vram: a transition of a private color attachment out of
    * VK_IMAGE_LAYOUT_UNDEFINED is one out of
    * VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT, which writes nothing on Gen10. Not
    * for g17p_storage_decomp, whose reset keeps the old body. */
   bool undefined_reads_zero;
   /* Atomic count of live per-memory g17p_storage_mem_binds entries for this
    * image (up to 3 planes), guarded by dev->g17p_storage_decomp.lock. */
   uint32_t g17p_storage_mem_bind_count;
   struct hk_g17p_storage_mem_bind g17p_storage_mem_binds[3];
   uint32_t g17p_storage_dev_dirty;
   /* 0 = no app STORAGE_BIT VkImageView created yet (zero-overhead dormant);
    * 1 = first STORAGE_BIT view registering (promoting dormant entries);
    * 2 = STORAGE_BIT view registered. Monotonic latch. */
   uint32_t g17p_storage_view_created;
   /* Atomic 0/1: set on compressed write or dormant UNDEFINED transition;
    * paired via SEQ_CST Dekker store-load with g17p_storage_view_created. */
   uint32_t g17p_storage_ever_compressed;
   /* Atomic, recent tile load/store sweeps of render passes and decompresses,
    * including those that writing uncompressed avoided. While there are few
    * sweeps for each decompress g17p_storage_demoted is 1, and writes use
    * uncompressed EOT / fills and leave tile_uncompressed metadata intact. */
   uint64_t g17p_storage_render_sweeps;
   uint32_t g17p_storage_decompress_count;
   uint32_t g17p_storage_demoted;
   /* Atomic bitmask of mip levels (0..31) whose metadata across all array
    * layers is guaranteed tile_uncompressed and not re-compressed since. */
   uint32_t g17p_storage_uncomp_mips;
   /* Atomic bitmask of array layers (0..63) of mip 0 whose metadata is
    * guaranteed tile_uncompressed and not re-compressed since, enabling
    * per-layer tracking on layered 2D arrays / cubemaps (array_layers <= 64). */
   uint64_t g17p_storage_uncomp_layers_m0;
   /* Atomic bitmasks of mip levels (0..31) where a non-demoted skipped-barrier
    * guard had to emit a submit-time prep, split by guard kind (full decompress
    * vs UNDEFINED reset-only) so a missed GENERAL decompress guard never
    * disables UNDEFINED reset elision on the same mip. Each (mip, kind) bit is
    * allowed at most one recovery on a clean inline transition (tracked in the
    * paired *_skip_recovered_*_mips masks), so one-off misses recover while
    * repeating multi-CB or multi-layer patterns converge within <= 2 preps
    * per (mip, kind) with zero oscillation. */
   uint32_t g17p_storage_skip_miss_decomp_mips;
   uint32_t g17p_storage_skip_miss_reset_mips;
   uint32_t g17p_storage_skip_recovered_decomp_mips;
   uint32_t g17p_storage_skip_recovered_reset_mips;
   /* Atomic 0/1: another live image overlapped this image's BO range. */
   uint32_t g17p_storage_has_va_alias;

   /* True when any plane is bound to an fd/dma-buf imported VkDeviceMemory. */
   bool alias_fd;

   /* Atomic: the value of the last fill that later passes may start from, and
    * how many more of them prepare for it (hk_cclear.h). */
   uint32_t cclear_passes;
   uint32_t cclear_value[4];

   /* Live non-disjoint image VA interval tracking on va_bind_mem->image_va_binds
    * for exact ALIAS_BIT att_bloom (hk_sync.c). Tree linkage and va_bind_mem are
    * protected by hk_device::image_va_binds_lock; has_va_alias is monotonic
    * atomic (0 -> 1 on any overlapping or untracked image/buffer bind on the
    * same VkDeviceMemory), and has_buf_va_alias is monotonic atomic (0 -> 1
    * only when a VkBuffer overlaps this image's backing range or the memory
    * falls back to memory-wide buffer aliasing). */
   struct uinterval_node va_bind_node;
   uint64_t va_bind_lo;
   uint64_t va_bind_hi;
   struct hk_device_memory *va_bind_mem;
   bool va_bind_tracked;
   /* True once hk_sync_note_image_bind() has run for this image. */
   bool va_bind_checked;
   /* True if this image was already aliased or ineligible during its own
    * hk_sync_note_image_bind() (immutable after bind, race-free to read). */
   bool bound_va_aliased;
   uint8_t has_va_alias;
   uint8_t has_buf_va_alias;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_image, vk.base, VkImage, VK_OBJECT_TYPE_IMAGE)

/* Sparse images never address +sparse_ro_offset (sampled reads use the
 * hardware sparse page table or primary VA, and writes/atomics use the
 * primary VA with scratch fill on unbound tiles). Under dynamic alias
 * tracking without capture/replay, skip the unused RO shadow and track exact
 * per-page bindings in dev->sparse_alias instead of pinning
 * HK_ALIAS_CAUSE_SPARSE unconditionally. */
static inline bool
hk_image_flags_single_va_sparse(const struct hk_device *dev,
                                VkImageCreateFlags create_flags)
{
   return dev->host_alias.dynamic &&
          (create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) &&
          !(create_flags &
            VK_IMAGE_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT);
}

static inline bool
hk_image_single_va_sparse(const struct hk_device *dev,
                          const struct hk_image *image)
{
   return hk_image_flags_single_va_sparse(dev, image->vk.create_flags);
}

static inline bool
hk_image_is_sparse_ro_only(const struct hk_image *image)
{
   return image &&
          __atomic_load_n(&image->sparse_ro_only, __ATOMIC_ACQUIRE) != 0 &&
          (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) != 0;
}

/* Fixed-function ZLS loads and stores directly through the image plane's VA
 * without an SSTT. Sparse depth/stencil residency therefore leaves unbound
 * pages unmapped so hardware soft faults read zero and drop stores instead of
 * aliasing the shared writable scratch page. Requires soft faults and
 * drm/aurora SKSM, whose render submission accepts unmapped attachment spans.
 */
static inline bool
hk_sparse_depth_stencil_supported(const struct agx_device *dev)
{
   return agx_sparse_unmapped_alias(dev) && dev->aurora_v2 &&
          dev->aurora_v2->info.sched_tier >= DRM_AURORA_TIER_SKSM_HAL200;
}

static inline bool
hk_image_sparse_unmapped(const struct agx_device *dev,
                         const struct hk_image *image)
{
   return image &&
          (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT) &&
          vk_format_is_depth_or_stencil(image->vk.format) &&
          hk_sparse_depth_stencil_supported(dev);
}

void hk_image_promote_alias_fd(struct hk_device *dev,
                               const struct hk_image *image);

static inline uint64_t
hk_image_plane_base_address(const struct hk_image_plane *plane)
{
   return plane->addr;
}

static inline uint64_t
hk_image_base_address(const struct hk_image *image, uint8_t plane)
{
   return hk_image_plane_base_address(&image->planes[plane]);
}

/* The GPU VA range [*lo, *hi) covering every bound plane of the image. Empty
 * (*lo >= *hi) while no plane is bound. */
static inline void
hk_image_va_range(const struct hk_image *image, uint64_t *lo, uint64_t *hi)
{
   *lo = UINT64_MAX;
   *hi = 0;
   for (unsigned p = 0; p < image->plane_count; ++p) {
      const struct hk_image_plane *plane = &image->planes[p];
      if (!plane->addr)
         continue;
      *lo = MIN2(*lo, plane->addr);
      *hi = MAX2(*hi, plane->addr + plane->layout.size_B);
   }
}

/* Packed 4:2:2 contains two luma samples and one pair of chroma samples
 * per four-component word. The shader reconstructs the full-resolution texels. */
static inline unsigned
hk_packed_ycbcr_bits(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_G8B8G8R8_422_UNORM:
   case VK_FORMAT_B8G8R8G8_422_UNORM: return 8;
   case VK_FORMAT_G10X6B10X6G10X6R10X6_422_UNORM_4PACK16:
   case VK_FORMAT_B10X6G10X6R10X6G10X6_422_UNORM_4PACK16: return 10;
   case VK_FORMAT_G12X4B12X4G12X4R12X4_422_UNORM_4PACK16:
   case VK_FORMAT_B12X4G12X4R12X4G12X4_422_UNORM_4PACK16: return 12;
   case VK_FORMAT_G16B16G16R16_422_UNORM:
   case VK_FORMAT_B16G16R16G16_422_UNORM: return 16;
   default: return 0;
   }
}

static inline bool
hk_packed_ycbcr_luma_first(VkFormat format)
{
   return format == VK_FORMAT_G8B8G8R8_422_UNORM ||
          format == VK_FORMAT_G10X6B10X6G10X6R10X6_422_UNORM_4PACK16 ||
          format == VK_FORMAT_G12X4B12X4G12X4R12X4_422_UNORM_4PACK16 ||
          format == VK_FORMAT_G16B16G16R16_422_UNORM;
}

static inline enum pipe_format
hk_format_to_pipe_format(VkFormat vkformat)
{
   if (hk_packed_ycbcr_bits(vkformat) > 8)
      return PIPE_FORMAT_R16G16_R16B16_422_UNORM;
   switch (vkformat) {
   case VK_FORMAT_R10X6_UNORM_PACK16:
   case VK_FORMAT_R12X4_UNORM_PACK16:
      return PIPE_FORMAT_R16_UNORM;
   case VK_FORMAT_R10X6G10X6_UNORM_2PACK16:
   case VK_FORMAT_R12X4G12X4_UNORM_2PACK16:
      return PIPE_FORMAT_R16G16_UNORM;
   default:
      return vk_format_to_pipe_format(vkformat);
   }
}

/* The native opaque black border puts 1.0 in hardware channel 3, ahead of the
 * format swizzle. Formats that read alpha from another channel get it wrong:
 * VK R4G4B4A4 and R5G5B5A1 (PIPE A4B4G4R4, A1B5G5R5) return (1,0,0,0), VK
 * B4G4R4A4 and B5G5R5A1 (PIPE A4R4G4B4, A1R5G5B5) return (0,0,1,0). */
static inline bool
hk_format_needs_opaque_black_emulation(enum pipe_format format)
{
   return util_format_description(format)->swizzle[3] < PIPE_SWIZZLE_W;
}

/* Scaled image samples use integer texels plus shader conversion to float.
 * Byte layout and component swizzles are identical to these integer formats. */
static inline enum pipe_format
hk_scaled_texture_format(enum pipe_format format)
{
   switch (format) {
#define SCALED(base) \
   case PIPE_FORMAT_##base##_SSCALED: return PIPE_FORMAT_##base##_SINT; \
   case PIPE_FORMAT_##base##_USCALED: return PIPE_FORMAT_##base##_UINT;
   SCALED(R8) SCALED(R8G8) SCALED(R8G8B8) SCALED(R8G8B8A8)
   SCALED(B8G8R8) SCALED(B8G8R8A8)
   SCALED(R16) SCALED(R16G16) SCALED(R16G16B16) SCALED(R16G16B16A16)
   SCALED(R10G10B10A2)
   SCALED(B10G10R10A2)
#undef SCALED
   default: return PIPE_FORMAT_NONE;
   }
}

/* Unsigned scaled filtering can use the hardware UNORM filter: conversion
 * back to the integer-valued float domain is affine and commutes with filtering. */
static inline enum pipe_format
hk_uscaled_normalized_format(enum pipe_format format)
{
   switch (format) {
#define USCALED(base) \
   case PIPE_FORMAT_##base##_USCALED: return PIPE_FORMAT_##base##_UNORM;
   USCALED(R8) USCALED(R8G8) USCALED(R8G8B8) USCALED(R8G8B8A8)
   USCALED(B8G8R8) USCALED(B8G8R8A8)
   USCALED(R16) USCALED(R16G16) USCALED(R16G16B16) USCALED(R16G16B16A16)
   USCALED(R10G10B10A2) USCALED(B10G10R10A2)
#undef USCALED
   default: return PIPE_FORMAT_NONE;
   }
}

/* Optimal RGB images use four-component storage. Transfers pack/unpack the
 * three API components on the GPU; descriptors force alpha to one. */
static inline enum pipe_format
hk_padded_image_format(enum pipe_format format)
{
   switch (format) {
#define RGB(bits, type) \
   case PIPE_FORMAT_R##bits##G##bits##B##bits##_##type: \
      return PIPE_FORMAT_R##bits##G##bits##B##bits##A##bits##_##type;
   RGB(8, UNORM) RGB(8, SNORM) RGB(8, UINT) RGB(8, SINT) RGB(8, SRGB)
   RGB(16, UNORM) RGB(16, SNORM) RGB(16, UINT) RGB(16, SINT) RGB(16, FLOAT)
   RGB(8, USCALED) RGB(8, SSCALED)
   RGB(16, USCALED) RGB(16, SSCALED)
   RGB(32, UINT) RGB(32, SINT) RGB(32, FLOAT)
#undef RGB
#define BGR(type) \
   case PIPE_FORMAT_B8G8R8_##type: return PIPE_FORMAT_B8G8R8A8_##type;
   BGR(UNORM) BGR(SNORM) BGR(UINT) BGR(SINT) BGR(SRGB)
   BGR(USCALED) BGR(SSCALED)
#undef BGR
   default: return format;
   }
}

static inline bool
hk_split_depth_stencil(VkFormat format)
{
   return format == VK_FORMAT_D32_SFLOAT_S8_UINT ||
          format == VK_FORMAT_D16_UNORM_S8_UINT;
}

/* Neither packed float representation round-trips all storage bits through
 * float channels (NaN payloads in R11G11B10, shared exponents in RGB9E5).
 * AGX2 transfers use an R32_UINT view instead. Such a view requires an
 * uncompressed image: lossless compression is channel-class dependent.
 */
static inline bool
hk_agx2_packed_float_copy(enum agx_chip chip, VkFormat format)
{
   return agx_chip_isa_encoding(chip) == AGX_ISA_ENCODING_AGX2 &&
          (format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
           format == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32);
}

/* Whether end-of-tile programs store R11G11B10F through its own class, under
 * the lane class of packed 32-bit formats (see hk_eot_key_format()), rather
 * than as the raw tile word through an R32_UINT PBE. The stored bytes are the
 * same. The reason is the end-of-tile PBE of the HAL200 profile: when an
 * end-of-tile program resolves a multisampled tile into its single-sample
 * target, only this class averages the packed fields. Through the raw 32-bit
 * class no resolved pixel is its samples' mean, and the wrong value changes
 * from run to run (aurora-r11g11b10f 2, res-eot). It is also the only class
 * that could write the format compressed. The PBE is shared across native
 * HAL200 SoCs (G17P and G16G), so all of them take it: measured on M4 (G16G),
 * M4 Pro (since c724930c), and M4 Max, and shared by A18 Pro.
 * M5 already stores the format in its own class (agx_rt0_pbe_format()). */
static inline bool
hk_eot_r11g11b10_own_class(const struct agx_device *dev)
{
   return agx_chip_native_agx3(dev->chip);
}

/* The format an end-of-tile PBE stores a target through. */
static inline enum pipe_format
hk_eot_pbe_format(const struct agx_device *dev, enum pipe_format format)
{
   return format == PIPE_FORMAT_R11G11B10_FLOAT &&
                hk_eot_r11g11b10_own_class(dev)
             ? format
             : agx_rt0_pbe_format(dev->chip, format);
}

/* The format an end-of-tile program stores a target as, which only selects
 * its IMGWBLK lane class. */
static inline enum pipe_format
hk_eot_key_format(const struct agx_device *dev, enum pipe_format format)
{
   return format == PIPE_FORMAT_R11G11B10_FLOAT &&
                hk_eot_r11g11b10_own_class(dev)
             ? PIPE_FORMAT_R10G10B10A2_UNORM
             : format;
}

static inline VkFormat
hk_depth_stencil_plane_format(VkFormat format, unsigned plane)
{
   if (!hk_split_depth_stencil(format))
      return format;
   return plane ? VK_FORMAT_S8_UINT :
      format == VK_FORMAT_D16_UNORM_S8_UINT ? VK_FORMAT_D16_UNORM : VK_FORMAT_D32_SFLOAT;
}

static inline bool
hk_depth_bias_is_int(VkFormat depth_format,
                     VkDepthBiasRepresentationEXT representation)
{
   return representation ==
             VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT ||
          representation == VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT ||
          hk_depth_stencil_plane_format(depth_format, 0) == VK_FORMAT_D16_UNORM;
}

/*
 * Based somewhat on the calculation in the PowerVR driver, and mostly trial &
 * error to pass CTS. This is a mess.
 */
static inline float
hk_depth_bias_factor(VkFormat format, bool exact,
                     VkDepthBiasRepresentationEXT representation)
{
   if (representation == VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT) {
      return 1.0f;
   } else if (hk_depth_stencil_plane_format(format, 0) == VK_FORMAT_D16_UNORM) {
      return agx_depth_bias_int_factor(16, exact);
   } else if (representation ==
              VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT) {
      return agx_depth_bias_int_factor(24, exact);
   } else {
      return 1.0f;
   }
}

static inline uint8_t
hk_image_aspects_to_plane(const struct hk_image *image,
                          VkImageAspectFlags aspectMask)
{
   /* Must only be one aspect unless it's depth/stencil */
   assert(aspectMask ==
             (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) ||
          util_bitcount(aspectMask) == 1);

   switch (aspectMask) {
   default:
      assert(aspectMask != VK_IMAGE_ASPECT_MEMORY_PLANE_3_BIT_EXT);
      return 0;

   case VK_IMAGE_ASPECT_STENCIL_BIT:
      return hk_split_depth_stencil(image->vk.format);

   case VK_IMAGE_ASPECT_PLANE_1_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT:
      return 1;

   case VK_IMAGE_ASPECT_PLANE_2_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT:
      return 2;
   }
}

struct agx_device;
bool hk_can_compress_format(const struct agx_device *dev, VkFormat format);

/* DRM_FORMAT_MOD_APPLE_INTERCHANGE: single-level, single-layer,
 * single-sample 2D colour images of the 32-bit 8-bit and 10-bit RGB/RGBA
 * formats the display coprocessor scans out, gated by
 * agx_chip_gen9_interchange(). pNext may be NULL (format queries). */
bool hk_interchange_format(const struct agx_device *dev, VkFormat format);

/* Bytes of the memory binding a plane covers: its layout, or for an AX03
 * plane its payload and metadata. */
static inline uint64_t
hk_ax03_plane_size_B(const struct hk_image_plane *plane)
{
   return plane->ax03.enabled
             ? plane->ax03.data_size_B + plane->ax03.meta_size_B
             : plane->layout.size_B;
}

/* AX03 video imports with DRM_FORMAT_MOD_APPLE_INTERCHANGE. */
struct hk_device;
struct hk_device_memory;
struct hk_cmd_buffer;
bool hk_ax03_format(const struct agx_device *dev, VkFormat format);
VkFormatFeatureFlags2 hk_ax03_features(VkFormatFeatureFlags2 optimal);
bool hk_ax03_supported(const struct agx_device *dev, VkFormat format,
                       VkImageType type, VkImageCreateFlags flags,
                       VkImageUsageFlags usage);
VkResult hk_ax03_image_init(
   struct hk_device *dev, struct hk_image *image, const VkImageCreateInfo *info,
   const VkImageDrmFormatModifierExplicitCreateInfoEXT *explicit_info);
VkResult hk_ax03_image_create_shadow(struct hk_device *dev,
                                     struct hk_image *image);
void hk_ax03_image_finish(struct hk_device *dev, struct hk_image *image);
bool hk_ax03_plane_bind(struct hk_image_plane *plane,
                        struct hk_device_memory *mem,
                        uint64_t memory_offset_B);
bool hk_ax03_barrier_acquires(const struct hk_cmd_buffer *cmd,
                              const VkImageMemoryBarrier2 *bar);
void hk_ax03_record_decode(struct hk_cmd_buffer *cmd, struct hk_image *image);

/* Pack a Vulkan depth clear value into D16_UNORM using exact double-precision
 * scaling to avoid single-precision double-rounding.
 *
 * For example, (float)0.3f = 0.300000011920928955078125; its exact product
 * with 65535 is 19660.500781238..., which rounds to 19661 (0x4ccd) on Apple
 * GPU rasterizers and under Vulkan fixed-point conversion. Single-precision
 * (0.3f * 65535.0f) rounds the intermediate product down to 19660.5f, which
 * round-to-nearest-even then ties down to 19660 (0x4ccc).
 *
 * Every binary32 float in [0, 1] has at most 24 significand bits and 65535 has
 * 16 bits (40 <= 53 double significand bits), so (double)depth * 65535.0 is
 * exact. Because 65535 is odd, the only exact half-integer in (0, 1) is
 * depth == 0.5f (32767.5 -> 32768 = 0x8000), so truncating + 0.5 matches exact
 * rational round-to-nearest-even across every binary32 float in [0, 1].
 */
static inline uint16_t
hk_pack_z16_unorm(float depth)
{
   if (!(depth > 0.0f))
      return 0;
   if (depth >= 1.0f)
      return 0xffffu;
   return (uint16_t)((double)depth * 65535.0 + 0.5);
}

void hk_clear_image(struct hk_cmd_buffer *cmd, struct hk_image *image,
                    enum pipe_format view_format, const uint32_t *clear_value,
                    const VkImageSubresourceRange *range, bool whole_3d);
bool hk_clear_image_rect(struct hk_cmd_buffer *cmd, struct hk_image *image,
                         VkImageAspectFlags aspect, uint32_t level,
                         uint32_t layer, const VkRect2D *rect,
                         const uint32_t *clear_value);
bool hk_whole_layer_uses_fast_clear(struct hk_cmd_buffer *cmd,
                                    struct hk_image *image, unsigned plane,
                                    uint32_t level, uint32_t base_layer,
                                    uint32_t layer_count, bool record);
void hk_clear_image_ex(struct hk_cmd_buffer *cmd, struct hk_image *image,
                       enum pipe_format view_format,
                       const uint32_t *clear_value,
                       const VkImageSubresourceRange *range, bool whole_3d,
                       bool layout_hidden);
void hk_clear_image_with_render(struct hk_cmd_buffer *cmd,
                                struct hk_image *image,
                                const VkClearValue *value,
                                const VkImageSubresourceRange *range);
bool hk_image_clear_leaves_stale_metadata(const struct hk_device *dev,
                                          const struct hk_image *image,
                                          VkImageAspectFlags aspects,
                                          uint32_t level);
void hk_init_zero_compressed_image(struct hk_cmd_buffer *cmd,
                                   struct hk_image *image,
                                   const VkImageSubresourceRange *range);
enum pipe_format hk_canonical_copy_format_pipe(enum pipe_format fmt);
bool hk_image_is_wsi_private_swapchain(const struct hk_image *image,
                                       const VkImageCreateInfo *pCreateInfo);
