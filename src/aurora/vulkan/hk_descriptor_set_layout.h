/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hk_private.h"

#include "vk_descriptor_set_layout.h"
#include "vk_object.h"

struct agx_device;
struct hk_device;
struct hk_physical_device;
struct hk_sampler;
struct vk_pipeline_layout;

struct hk_descriptor_set_binding_layout {
   /* The type of the descriptors in this binding */
   VkDescriptorType type;

   /* Flags provided when this binding was created */
   VkDescriptorBindingFlags flags;

   /* Shader stages that may access this binding */
   VkShaderStageFlags stage_flags;

   /* Number of array elements in this binding (or size in bytes for inline
    * uniform data)
    */
   uint32_t array_size;

   /* Offset into the descriptor buffer where this descriptor lives */
   uint32_t offset;

   /* Stride between array elements in the descriptor buffer. A multi-plane
    * sampler binding in a descriptor buffer layout takes one combined image
    * sampler descriptor per plane. */
   uint16_t stride;

   /* Index into the dynamic buffer binding array */
   uint8_t dynamic_buffer_index;

   /* Immutable samplers (or NULL if no immutable samplers) */
   struct hk_sampler **immutable_samplers;
};

#define HK_LAYOUT_MAX_PAD_HOLES 8

struct hk_layout_pad_hole {
   uint32_t offset;
   uint32_t size;
};

struct hk_descriptor_set_layout {
   struct vk_descriptor_set_layout vk;

   /* Unique non-zero device-wide ID assigned at hk_CreateDescriptorSetLayout()
    * (0 for deserialized compiler-only layouts). */
   uint64_t layout_id;

   /* Selects both hardware descriptor size and the surrounding Honeykrisp
    * software descriptor ABI.  This is persistent pipeline-layout state, not
    * a property that may be inferred from sizeof(agx_texture_packed).
    */
   uint8_t descriptor_generation;

   /* G17P native heap indices are zero-based. Other chips retain AGX2's
    * software descriptor bias; descriptor generation alone does not select
    * this ABI because Gen9 covers several distinct chips. */
   bool native_sampler_indices;
   bool border_swizzle_from_image;
   /* True on chips whose sampler word has no hardware LOD-bias field (Gen4),
    * so standalone sampler descriptors keep software bias in lod_bias_fp16. */
   bool sampler_lod_bias_in_desc;

   /* Precomputed at layout creation: true if the layout or any binding permits
    * UPDATE_AFTER_BIND or UPDATE_UNUSED_WHILE_PENDING. */
   bool has_update_after_bind;

   /* Precomputed at layout creation: true if any vertex-visible image binding
    * permits UPDATE_AFTER_BIND or UPDATE_UNUSED_WHILE_PENDING. */
   bool has_uab_vs_images;

   /* Precomputed at layout creation: true if any graphics-visible image
    * binding permits UPDATE_AFTER_BIND or UPDATE_UNUSED_WHILE_PENDING. */
   bool has_uab_gfx_images;

   /* Precomputed at layout creation: true if any compute-visible image
    * binding permits UPDATE_AFTER_BIND or UPDATE_UNUSED_WHILE_PENDING. */
   bool has_uab_cs_images;

   /* Precomputed at layout creation: true if any compute-visible image
    * binding permits UPDATE_UNUSED_WHILE_PENDING (host may update unused
    * elements concurrently while a submission referencing the set executes). */
   bool has_uab_cs_img_update_unused;

   /* Precomputed at layout creation: true if any compute-visible storage image,
    * storage texel buffer, or mutable binding carries
    * VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT. */
   bool has_uab_cs_storage_update_unused;

   /* Precomputed at layout creation/deserialization: whether any binding that
    * permits UPDATE_AFTER_BIND or UPDATE_UNUSED_WHILE_PENDING can change a
    * sampler's MIN/MAX reduction mode or border-emulation requirement after
    * bind. Zero-initialized test fixtures leave uab_sampler_classified false
    * and fall back conservatively to has_update_after_bind. */
   bool uab_sampler_classified;
   bool has_uab_minmax_samplers;
   bool has_uab_border_samplers;

   /* Precomputed at layout creation: true if any single-element STORAGE_BUFFER
    * binding without layout or binding flags is visible to compute shaders and
    * needs CPU backing provenance (hk_descriptor_set::storage_backings). */
   bool has_compute_storage_backing;

   /* Precomputed at layout creation: true if any binding carries immutable
    * samplers that must be initialized on vkAllocateDescriptorSets(). */
   bool has_immutable_samplers;

   /* Descriptor-level hash of immutable samplers (0 when none), covering
    * hardware sampler heap indices and border values excluded from the
    * shader-cache vk.blake3 key so push descriptor layout switches always
    * refresh immutable sampler bytes. */
   uint64_t immutable_samplers_hash;

   /* Precomputed at layout creation: true if any immutable sampler requires
    * software MIN/MAX reduction emulation (sampler->minmax_flags != 0). */
   bool has_minmax_immutable_sampler;

   /* Precomputed at layout creation: HK_BORDER_SAMPLER_* bitmask of immutable
    * samplers that require border emulation (HK_BORDER_SAMPLER_CUSTOM for
    * unconditional custom borders; HK_BORDER_SAMPLER_DEFERRED_RGBA4 for
    * standalone deferred FLOAT_OPAQUE_BLACK samplers). Combined deferred
    * samplers are checked per-write against view->is_rgba4. */
   uint8_t immutable_border_sampler_flags;

   /* Precomputed at layout creation: true if any binding uses
    * VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT or MUTABLE_EXT. */
   bool has_variable_binding;
   bool has_mutable_binding;

   /* Alignment padding holes between bindings and at the aligned tail of
    * [0, align64(non_variable_descriptor_buffer_size, HK_MIN_UBO_ALIGNMENT)).
    * pad_holes_complete is true iff every such hole fits in pad_holes[]. */
   bool pad_holes_complete;
   uint8_t pad_hole_count;
   struct hk_layout_pad_hole pad_holes[HK_LAYOUT_MAX_PAD_HOLES];

   /* Size of the descriptor buffer for this descriptor set */
   /* Does not contain the size needed for variable count descriptors */
   uint32_t non_variable_descriptor_buffer_size;

   /* VK_EXT_descriptor_buffer: the size with the variable-count binding at
    * its layout descriptorCount (vkGetDescriptorSetLayoutSizeEXT()). */
   uint32_t max_buffer_size;

   /* VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT: the
    * set's descriptors (non_variable_descriptor_buffer_size bytes) and their
    * device-lifetime GPU copy, bound by
    * vkCmdBindDescriptorBufferEmbeddedSamplers2EXT(). */
   void *embedded_samplers;
   struct agx_bo *embedded_samplers_bo;

   /* Number of bindings in this descriptor set */
   uint32_t binding_count;

   /* Bindings in this descriptor set */
   struct hk_descriptor_set_binding_layout binding[0];
};

static inline bool
hk_descriptor_set_layout_allows_update_after_bind(
   const struct hk_descriptor_set_layout *layout)
{
   return !layout || layout->has_update_after_bind;
}

static inline bool
hk_descriptor_set_layout_allows_uab_minmax_samplers(
   const struct hk_descriptor_set_layout *layout)
{
   if (!layout)
      return true;
   return layout->uab_sampler_classified ? layout->has_uab_minmax_samplers
                                         : layout->has_update_after_bind;
}

static inline bool
hk_descriptor_set_layout_allows_uab_border_samplers(
   const struct hk_descriptor_set_layout *layout)
{
   if (!layout)
      return true;
   return layout->uab_sampler_classified ? layout->has_uab_border_samplers
                                         : layout->has_update_after_bind;
}

static inline uint16_t
hk_sampler_descriptor_index(const struct hk_descriptor_set_layout *layout,
                            uint16_t heap_index)
{
   return heap_index + (layout->native_sampler_indices ? 0 : 28);
}

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_descriptor_set_layout, vk.base,
                               VkDescriptorSetLayout,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT)

bool hk_descriptor_stride_align_for_type(
   const struct hk_physical_device *pdev, VkDescriptorType type,
   const VkMutableDescriptorTypeListEXT *type_list, uint32_t *stride,
   uint32_t *alignment);

bool hk_descriptor_stride_align_for_layout(
   const struct hk_physical_device *pdev, VkDescriptorSetLayoutCreateFlags flags,
   VkDescriptorType type, const VkMutableDescriptorTypeListEXT *type_list,
   uint32_t *stride, uint32_t *alignment);

/* The size of one descriptor of this type in a descriptor buffer */
uint32_t hk_descriptor_buffer_size(const struct agx_device *dev,
                                   VkDescriptorType type);

/* The alignment of a set in a descriptor buffer */
uint32_t hk_descriptor_buffer_offset_alignment(const struct agx_device *dev);

void hk_descriptor_set_layout_hash(struct hk_descriptor_set_layout *layout);

struct blob;
struct blob_reader;

/* Writes the part of `layout` that compiling a shader against it reads: the
 * fields hk_descriptor_set_layout_hash() covers. Returns false, and writes
 * nothing, for a layout with immutable or embedded samplers, which a blob
 * cannot carry. */
bool hk_descriptor_set_layout_serialize(
   struct blob *blob, const struct hk_descriptor_set_layout *layout);

/* Rebuilds a layout that hk_descriptor_set_layout_serialize() wrote, to
 * compile shaders against; no descriptor set is allocated from it. Returns
 * NULL if the blob holds no layout of this device. The caller owns the one
 * reference. */
struct hk_descriptor_set_layout *
hk_descriptor_set_layout_deserialize(struct hk_device *dev,
                                     struct blob_reader *blob);

static inline struct hk_descriptor_set_layout *
vk_to_hk_descriptor_set_layout(struct vk_descriptor_set_layout *layout)
{
   return container_of(layout, struct hk_descriptor_set_layout, vk);
}
