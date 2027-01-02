/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Recorded-dependency tracking for Honeykrisp control streams.
 *
 * A command buffer is a list of control streams, each submitted as one
 * render (VDM) or compute (CDM) command. The kernel orders commands through
 * two per-command fields, vdm_barrier and cdm_barrier, each naming a prefix
 * of the respective subqueue that must complete before the command runs
 * (include/drm-uapi/asahi_drm.h, drm_asahi_cmd_header). The value NONE means
 * the command waits on nothing on that subqueue, not even earlier submits.
 *
 * Vulkan orders work through explicit dependencies: pipeline barriers,
 * events, subpass dependencies (which the common render-pass code lowers to
 * pipeline barriers) and semaphores. Every one of them is prefix-shaped: the
 * first synchronization scope of vkCmdPipelineBarrier2 is "all commands
 * earlier in submission order" restricted to the source stages, and the
 * second is "all commands later in submission order" restricted to the
 * destination stages (Vulkan 1.3, 7.6 "Pipeline Barriers"). The kernel's
 * prefix encoding therefore loses nothing against the barrier model on one
 * queue; what it cannot express is stage granularity (a barrier from vertex
 * work into fragment work still waits on and gates whole commands), and it
 * cannot distinguish two commands in the same prefix. Both would need UAPI
 * extensions.
 *
 * This module records, per stream, the latest earlier stream on each
 * subqueue that a recorded dependency orders it after ("cut"), plus which
 * kinds of pre-command-buffer work it must wait on ("prior"). Kinds
 * approximate the Vulkan stage classes at the granularity the hardware has:
 * graphics, compute and transfer. Streams the driver adds on its own
 * (queries, timestamps, events, heap management) carry the implicit orderings
 * Vulkan requires of them; a stream a meta operation records inherits the
 * application dependency it stands in for because it is created under the
 * same recorded state.
 *
 * At submission the cuts become exact prefix indices, cross-command-buffer
 * dependencies are resolved against the other command buffers in the same
 * submission. With EXACT_PRIOR_BARRIERS, dependencies reaching before this
 * submission name exact queue-local hardware ordinals; destination requirements
 * persist across submissions. Older kernels retain the "all earlier submits"
 * representation and existing per-submit requirement lifetime.
 */
#pragma once

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "vulkan/vulkan_core.h"

struct hk_buffer;
struct hk_cmd_buffer;
struct hk_descriptor_set;
struct vk_image;
struct list_head;
struct hk_cs;
struct hk_device;
struct hk_device_memory;
struct hk_image;
struct hk_queue;

/* Bitmask of VkImageType classes (1D, 2D/Cube/MS/Rect/Subpass, 3D) accessed by
 * a shader or targeted by a render's attachments / pure-image compute stream.
 * Zero means none (or unknown/legacy when a stream or shader lacks a proof,
 * which callers treat conservatively as HK_IMG_DIM_ALL). */
enum hk_img_dim_bits {
   HK_IMG_DIM_1D = 1u << 0,
   HK_IMG_DIM_2D = 1u << 1,
   HK_IMG_DIM_3D = 1u << 2,
   HK_IMG_DIM_ALL = HK_IMG_DIM_1D | HK_IMG_DIM_2D | HK_IMG_DIM_3D,
};

/* Which class of Vulkan pipeline stages a stream's work belongs to. Streams
 * the driver adds for its own bookkeeping are HK_SYNC_ALL: every source scope
 * covers them and they wait as their own semantics require. Streams that only
 * write timestamps are HK_SYNC_STAMP instead.
 */
enum hk_sync_kind {
   HK_SYNC_GFX = 1 << 0,
   HK_SYNC_COMPUTE = 1 << 1,
   HK_SYNC_XFER = 1 << 2,
   HK_SYNC_ALL = HK_SYNC_GFX | HK_SYNC_COMPUTE | HK_SYNC_XFER,

   /* Destination scopes only, never a stream's kind: graphics work in the
    * fragment and attachment stages alone. A render's fragment half waits on
    * requirements of both graphics classes, its vertex (tiling) half only on
    * HK_SYNC_GFX ones. Every other graphics destination, and every stream
    * kind, counts as HK_SYNC_GFX. */
   HK_SYNC_GFX_FRAG = 1 << 3,

   /* Destination scopes only: pre-rasterization shaders that read images.
    * An image barrier can only order the image's own accesses, and a
    * pre-rasterization stage accesses an image only through a shader that
    * reads one. On G17P and M5, image barriers therefore name this class
    * (and the fragment class) where other dependencies name HK_SYNC_GFX: a
    * render's fragment half always waits on it, its vertex half only once it
    * draws with a pre-rasterization shader that reads images
    * (hk_sync_vertex_images). Other chips never record it. */
   HK_SYNC_GFX_IMG = 1 << 4,

   /* Stream kinds only, never a destination scope: work that can write
    * memory a later pre-rasterization stage reads other than through an
    * image. Graphics work writes such memory only from shaders (storage,
    * atomics), through transform feedback, through attachments that can
    * alias other resources, and in its pre- and post-graphics streams; a
    * render without any of those writes only its attachments, which a later
    * pre-rasterization stage can read only through an image (HK_SYNC_GFX_IMG).
    * Every stream of another kind is counted too. On M5 and G17P a
    * dependency from graphics work to pre-rasterization stages orders a
    * render's vertex half only after the latest such stream on the render
    * subqueue (hk_sync_barrier()). */
   HK_SYNC_GFX_MEM = 1 << 5,

   /* Stream kinds and first scopes only, never named by an application
    * dependency: a command the driver records to carry a timestamp alone, to
    * copy timestamps (hk_sync_write_timestamp()), or to publish post-graphics
    * query availability (hk_flush_oq_pending(),
    * hk_queue_query_available_write()). It writes nothing but query memory,
    * which only query commands, events, and later timestamps observe, so only
    * their first scopes name it (HK_SYNC_QUERY_SCOPE, hk_sync_stamp_scope());
    * a pipeline barrier, even an ALL_COMMANDS one, does not order later work
    * after it. It waits like work of every class (hk_sync_full_kinds()). */
   HK_SYNC_STAMP = 1 << 6,

   /* Stream kinds and first scopes only, never named by an application
    * dependency: a command that resets timestamp queries
    * (hk_CmdResetQueryPool()). Like HK_SYNC_STAMP it writes nothing but
    * query memory, and only later query commands and timestamps are in its
    * second scope (Vulkan 1.4, 17.2: the reset is ordered against the
    * commands that reference the same queries). Unlike a timestamp write it
    * is not in the first scope of another reset: two resets write the same
    * values, so their order does not matter. It waits like work of every
    * class. */
   HK_SYNC_QRESET = 1 << 7,

   /* Stream kinds only, never a destination scope: a VDM transfer render
    * (HK_SYNC_XFER) that also writes memory other than its attachments
    * (HK_SYNC_GFX_MEM). On native AGX3 and M5, narrowing a transfer-source
    * dependency for pre-rasterization work maps HK_SYNC_XFER to this class
    * instead of HK_SYNC_GFX_MEM so a pure COPY -> VERTEX barrier does not
    * wait on unrelated memory-writing graphics renders. */
   HK_SYNC_XFER_MEM = 1 << 8,

   /* Destination scopes only, never a stream's kind: pre-rasterization
    * shaders that read or write external memory (SSBOs, BDA/global memory,
    * texel buffers, images, ray queries, or external writes/XFB). On native
    * AGX3 and M5, a memory or buffer barrier whose destination stages are
    * pre-raster shader stages and whose destination accesses cover only
    * shader memory/image accesses (SHADER_READ / SHADER_STORAGE_READ /
    * SHADER_SAMPLED_READ / SHADER_WRITE / SHADER_STORAGE_WRITE, plus
    * non-pre-raster accesses) names this class (alongside HK_SYNC_GFX_FRAG
    * and HK_SYNC_GFX_IMG) instead of unconditional HK_SYNC_GFX: a render's
    * fragment half always waits on it, while its vertex half waits only once
    * it draws with a pre-rasterization stage that may read/write external
    * memory (hk_sync_vertex_mem()). VBO/IBO/UBO/indirect/execution-only
    * barriers keep unconditional HK_SYNC_GFX. */
   HK_SYNC_GFX_VTX_MEM = 1 << 9,

   /* Destination scopes only, never a stream's kind: pre-rasterization vertex
    * attribute or index buffer reads (VERTEX_ATTRIBUTE_READ / INDEX_READ on
    * VERTEX_INPUT / VERTEX_ATTRIBUTE_INPUT / INDEX_INPUT / ALL_GRAPHICS).
    * A render's vertex half joins this class only once it records an indexed
    * draw, a vertex shader with attribs_read != 0, or a complex/software
    * pre-raster stage (hk_sync_vertex_vb()). */
   HK_SYNC_GFX_VTX_VB = 1 << 10,

   /* Destination scopes only, never a stream's kind: pre-rasterization uniform
    * buffer reads (UNIFORM_READ). A render's vertex half joins this class only
    * once it draws with a pre-rasterization shader that may read a UBO
    * (hk_sync_vertex_ubo()). */
   HK_SYNC_GFX_VTX_UBO = 1 << 11,

   /* The DRAW_INDIRECT and CONDITIONAL_RENDERING stages that ALL_GRAPHICS
    * includes. Both are stages of compute work too.
    *
    * In a stream's kind: the compute work that reads its parameters from
    * application memory there, which is an indirect dispatch or trace, or a
    * dispatch under a predicate. Such a stream is always HK_SYNC_COMPUTE too, so
    * whatever names compute work names it. The driver's own indirect launches,
    * whose parameters it writes itself, are plain HK_SYNC_COMPUTE.
    *
    * As a destination scope: that work without the other dispatches. A
    * destination that names compute work as well has HK_SYNC_COMPUTE instead of
    * this class. What later barriers chain with is HK_SYNC_CHAIN_COMPUTE.
    *
    * Direct dispatches and traces right after a barrier to ALL_GRAPHICS do not
    * wait for it. A second scope includes the logically later stages, so Vulkan
    * orders them too. Not waiting is a deliberate, pre-existing gap: it avoids
    * extra waits of compute work for renders at every such barrier. */
   HK_SYNC_GFX_INDIRECT = 1 << 12,

   /* How far a dependency chain has got, for the stages that the classes above
    * do not tell apart. Never a stream's kind, and no stream waits for a
    * requirement on one: only a later dependency that starts there takes it
    * over (hk_sync_chain_kinds()). In a requirement's first scope they say
    * where in the pipeline its graphics stages end, next to HK_SYNC_GFX
    * (hk_sync_first_scope()). */

   /* Draw indirect, index and vertex input. */
   HK_SYNC_CHAIN_INPUT = 1 << 13,
   /* The shaders before the fragment shader. */
   HK_SYNC_CHAIN_GEOM = 1 << 14,
   /* The compute shader. ALL_GRAPHICS as a second scope reaches it through its
    * DRAW_INDIRECT stage, which is the first one of every dispatch and ray
    * trace: COPY -> ALL_GRAPHICS then COMPUTE_SHADER -> COPY orders the two
    * copies. A second scope that names compute work as well has
    * HK_SYNC_COMPUTE instead of this class. */
   HK_SYNC_CHAIN_COMPUTE = 1 << 15,

   /* These two are in first scopes only, and share their bits with classes that
    * are never in one. No stream is of those kinds either, so in a first scope
    * the bits name no work to wait for. */

   /* On the render subqueue: HK_SYNC_CHAIN_COMPUTE for the vertex half of a
    * render, which takes the chain only as far as the latest render that wrote
    * memory (HK_SYNC_GFX_MEM). The others wrote attachments alone, and a vertex
    * shader that reads those as images waits through HK_SYNC_GFX_IMG. */
   HK_SYNC_CHAIN_COMPUTE_MEM = HK_SYNC_GFX_VTX_VB,

   /* Compute work without the compute shader, which is builds and copies of
    * acceleration structures and builds of micromaps. Each is a pipeline of
    * one stage with nothing before it, so it continues what HK_SYNC_COMPUTE
    * waits for and not HK_SYNC_CHAIN_COMPUTE (hk_sync_src_after_indirect()). */
   HK_SYNC_CHAIN_BUILD = HK_SYNC_GFX_VTX_UBO,
};

#define HK_SYNC_NUM_KINDS 16

/* The destination classes that only chains read. */
#define HK_SYNC_CHAIN_CLASSES                                                  \
   (HK_SYNC_CHAIN_INPUT | HK_SYNC_CHAIN_GEOM | HK_SYNC_CHAIN_COMPUTE)

/* The graphics stages a first scope ends with. It takes in the ones before
 * them, so it has their bits too. */
#define HK_SYNC_CHAIN_GFX                                                      \
   (HK_SYNC_CHAIN_INPUT | HK_SYNC_CHAIN_GEOM | HK_SYNC_GFX_FRAG)

/* Everything in a first scope that only says what it chains with. The other
 * bits are the kinds of work it waits for. */
#define HK_SYNC_CHAIN_STAGES                                                   \
   (HK_SYNC_CHAIN_GFX | HK_SYNC_CHAIN_COMPUTE | HK_SYNC_CHAIN_COMPUTE_MEM |    \
    HK_SYNC_CHAIN_BUILD)

/* The graphics stages in the order of the pipeline, as coarse as a dependency
 * chain through them is tracked (hk_cs::pending_gfx_chain). A second scope
 * includes all logically later stages and a first scope all logically earlier
 * ones, so a barrier continues a chain if its latest source stage is the
 * earliest stage the chain has reached, or a later one. */
enum hk_sync_gfx_stage {
   HK_SYNC_GFX_STAGE_NONE = 0,
   /* Indirect draw parameters and conditional rendering. */
   HK_SYNC_GFX_STAGE_INDIRECT,
   /* Index and vertex attribute fetch. */
   HK_SYNC_GFX_STAGE_VERTEX_INPUT,
   /* Vertex to mesh shaders, and transform feedback. */
   HK_SYNC_GFX_STAGE_PRE_RASTER,
   /* Fragment work and attachment accesses. */
   HK_SYNC_GFX_STAGE_FRAGMENT,
};

static inline uint16_t
hk_sync_with_xfer_mem(uint16_t kind, bool is_vdm)
{
   if (is_vdm && (kind & (HK_SYNC_XFER | HK_SYNC_GFX_MEM)) ==
                    (HK_SYNC_XFER | HK_SYNC_GFX_MEM))
      return kind | HK_SYNC_XFER_MEM;
   return kind & ~HK_SYNC_XFER_MEM;
}

/* Every kind a stream can be of: a first scope naming all of them is every
 * earlier stream on a subqueue. */
#define HK_SYNC_STREAM_KINDS (HK_SYNC_ALL | HK_SYNC_STAMP | HK_SYNC_QRESET)

/* The first scope of a query command (reset, result copy, property write):
 * every earlier stream, timestamp carriers included. */
#define HK_SYNC_QUERY_SCOPE HK_SYNC_STREAM_KINDS

/* The first scope of a timestamp query reset: every earlier stream but other
 * timestamp query resets. */
#define HK_SYNC_QRESET_SCOPE (HK_SYNC_STREAM_KINDS & ~HK_SYNC_QRESET)

/* The first scope of a timestamp or event of the given source kinds: an
 * earlier timestamp write is in it unless it is empty (TOP_OF_PIPE). */
static inline uint16_t
hk_sync_stamp_scope(uint16_t src_kinds)
{
   return src_kinds ? src_kinds | HK_SYNC_STAMP : 0;
}

/* The destination classes a stream of the given kinds belongs to: graphics
 * work is in every graphics class (HK_SYNC_GFX_FRAG, HK_SYNC_GFX_IMG,
 * HK_SYNC_GFX_VTX_MEM), and a timestamp stream in every class. A stream waits
 * for the requirements carried in for each of them. */
static inline uint16_t
hk_sync_full_kinds(uint16_t kinds)
{
   if (kinds & (HK_SYNC_STAMP | HK_SYNC_QRESET))
      kinds |= HK_SYNC_ALL;
   return kinds & HK_SYNC_GFX
             ? kinds | HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG |
                  HK_SYNC_GFX_VTX_MEM | HK_SYNC_GFX_VTX_VB |
                  HK_SYNC_GFX_VTX_UBO
             : kinds;
}

/* A first scope with the stages its chains continue from. Scopes that come from
 * Vulkan stages name them (hk_sync_chain_src()); one that has only kinds may
 * hold any stage of its work. Requirements are merged by OR, so every scope
 * that names graphics or compute work has to say this. */
static inline uint16_t
hk_sync_first_scope(uint16_t src_kinds)
{
   if (src_kinds & HK_SYNC_CHAIN_STAGES)
      return src_kinds;
   return src_kinds | (src_kinds & HK_SYNC_GFX ? HK_SYNC_CHAIN_GFX : 0) |
          (src_kinds & HK_SYNC_COMPUTE ? HK_SYNC_CHAIN_COMPUTE : 0);
}

/* A second scope with the classes that carry its chains, in the same way: from
 * hk_sync_chain_dst(), or everything its kinds may stand for. */
static inline uint16_t
hk_sync_second_scope(uint16_t dst_kinds)
{
   const uint16_t pre_raster = HK_SYNC_GFX | HK_SYNC_GFX_IMG |
                               HK_SYNC_GFX_VTX_MEM | HK_SYNC_GFX_VTX_VB |
                               HK_SYNC_GFX_VTX_UBO;
   if (dst_kinds & HK_SYNC_CHAIN_CLASSES)
      return dst_kinds;
   if (dst_kinds & pre_raster)
      dst_kinds |= HK_SYNC_CHAIN_INPUT | HK_SYNC_CHAIN_GEOM;
   if (dst_kinds & HK_SYNC_GFX_INDIRECT)
      dst_kinds |= HK_SYNC_CHAIN_COMPUTE;
   return dst_kinds;
}

/* A first scope whose compute work is not the compute shader
 * (HK_SYNC_CHAIN_BUILD). */
static inline uint16_t
hk_sync_build_scope(uint16_t scope)
{
   return scope & HK_SYNC_CHAIN_COMPUTE
             ? (scope & ~HK_SYNC_CHAIN_COMPUTE) | HK_SYNC_CHAIN_BUILD
             : scope;
}

/* The classes whose carried requirements a dependency on the kinds in prior
 * takes over. What earlier command buffers made work of those kinds wait for
 * comes before this dependency's first scope, so it comes before its second
 * scope too, whether or not such work was recorded in between: COPY ->
 * FRAGMENT at the end of one command buffer and FRAGMENT -> COPY at the start
 * of the next order the two copies. barrier_source_dependencies_from_req()
 * does the same within a command buffer.
 *
 * A graphics stage takes over only what it or an earlier stage waits for: COPY
 * -> VERTEX_SHADER then INDEX_INPUT -> COPY form no chain. Every graphics
 * dependency reaches the fragment stages, so a scope that holds them reads the
 * classes of graphics work, which image barriers may have narrowed, and not
 * the chain classes. Timestamps and query resets are in no pipeline barrier's
 * scope and start no chain. HK_SYNC_CHAIN_COMPUTE_MEM takes over a part of the
 * compute classes only, so it is not in the result
 * (hk_sync_chain_kinds_any()). */
static inline uint16_t
hk_sync_chain_kinds(uint16_t prior)
{
   const uint16_t scope = hk_sync_first_scope(prior);
   uint16_t kinds = scope & HK_SYNC_XFER;
   if (scope & HK_SYNC_GFX_FRAG)
      kinds |= hk_sync_full_kinds(HK_SYNC_GFX);
   else if (scope & HK_SYNC_CHAIN_GEOM)
      kinds |= HK_SYNC_CHAIN_GEOM;
   else if (scope & HK_SYNC_CHAIN_INPUT)
      kinds |= HK_SYNC_CHAIN_INPUT;
   if (scope & (HK_SYNC_CHAIN_COMPUTE | HK_SYNC_CHAIN_BUILD))
      kinds |= HK_SYNC_COMPUTE;
   if (scope & HK_SYNC_CHAIN_COMPUTE)
      kinds |= HK_SYNC_CHAIN_COMPUTE;
   return kinds;
}

/* The same with the classes it takes over in part. */
static inline uint16_t
hk_sync_chain_kinds_any(uint16_t prior)
{
   return hk_sync_chain_kinds(prior) |
          (prior & HK_SYNC_CHAIN_COMPUTE_MEM
              ? HK_SYNC_COMPUTE | HK_SYNC_CHAIN_COMPUTE
              : 0);
}

/* What the vertex half of a render takes of a dependency on the render
 * subqueue: the renders that wrote memory. HK_SYNC_GFX_MEM is every one of
 * them, transfer renders and the compute work of this subqueue included, so
 * where it stands for HK_SYNC_GFX no chain can add another. Naming the compute
 * work as well would chain to whole renders. */
static inline uint16_t
hk_sync_vertex_prior(uint16_t prior)
{
   if (prior & HK_SYNC_GFX) {
      prior = (prior & ~(HK_SYNC_GFX | HK_SYNC_COMPUTE | HK_SYNC_CHAIN_GFX)) |
              HK_SYNC_GFX_MEM;
      if (prior & HK_SYNC_XFER)
         prior = (prior & ~HK_SYNC_XFER) | HK_SYNC_XFER_MEM;
   }
   const uint16_t compute = HK_SYNC_CHAIN_COMPUTE | HK_SYNC_CHAIN_BUILD;
   if (prior & compute)
      prior = (prior & ~compute) | HK_SYNC_CHAIN_COMPUTE_MEM;
   return prior;
}

/* A dependency's first scope with what else a wait for it covers: every
 * HK_SYNC_XFER_MEM render also carries HK_SYNC_GFX_MEM,
 * HK_SYNC_CHAIN_COMPUTE_MEM is at most either of the two that imply it, and
 * HK_SYNC_CHAIN_BUILD is a part of HK_SYNC_CHAIN_COMPUTE. */
static inline uint16_t
hk_sync_prior_cover(uint16_t prior)
{
   if (prior & HK_SYNC_GFX_MEM)
      prior |= HK_SYNC_XFER_MEM | HK_SYNC_CHAIN_COMPUTE_MEM;
   if (prior & HK_SYNC_CHAIN_COMPUTE)
      prior |= HK_SYNC_CHAIN_COMPUTE_MEM | HK_SYNC_CHAIN_BUILD;
   return prior;
}

/* Subqueue index: 0 render (VDM), 1 compute (CDM). */
enum hk_sync_sq {
   HK_SYNC_VDM = 0,
   HK_SYNC_CDM = 1,
};

#define HK_SYNC_NUM_SQ 2

static inline bool
hk_sync_submit_stream_count_fits(const uint64_t sq_count[HK_SYNC_NUM_SQ])
{
   /* Leave room for a leading carrier and a trailing host flush, and for
    * up to two positions per command in submission bookkeeping. */
   const uint64_t max_streams = UINT32_MAX / 2 - 2;
   return sq_count[HK_SYNC_VDM] <= max_streams &&
          sq_count[HK_SYNC_CDM] <= max_streams - sq_count[HK_SYNC_VDM];
}

/* A requirement on one subqueue: the latest stream recorded in this command
 * buffer that must complete first (NULL: none in this command buffer), and
 * the kinds of streams recorded before this command buffer that must
 * complete first.
 */
struct hk_sync_dep {
   struct hk_cs *cut;
   uint16_t prior;
   /* Image bloom for attachment-only VDM->CDM/FRG barriers (0 or UINT64_MAX = all). */
   uint64_t rpack_vdm_img_bloom;
};

static inline void
hk_sync_dep_merge_prior(struct hk_sync_dep *dst, uint16_t prior, uint64_t bloom)
{
   if (prior & HK_SYNC_GFX) {
      if ((dst->prior & HK_SYNC_GFX) && !dst->rpack_vdm_img_bloom)
         dst->rpack_vdm_img_bloom = UINT64_MAX;
      dst->rpack_vdm_img_bloom |= bloom ?: UINT64_MAX;
   }
   dst->prior |= prior;
}

/*
 * Represents a firmware timestamp request.  Handle is a kernel timestamp object
 * handle, not a GEM handle.
 *
 * The kernel/firmware uses the handle/offset_B to write. We use the address to
 * read the results back. We could deduplicate this, but this is convenient.
 */
struct agx_bo;

struct agx_timestamp_req {
   uint64_t addr;
   /* Host-mapped backing BO and base CPU pointer of the timestamp query pool
    * (offset 0 of pool->bo), populated when the slot is 8-byte aligned and
    * in-bounds for host-published timestamp aliasing. Never reference-counted
    * across command buffer lifetime (submit pins pool_bo while in flight). */
   struct agx_bo *pool_bo;
   void *pool_map;
   uint32_t handle;
   uint32_t offset_B;
   /* A VkEvent status word set by the retirement timestamp
    * (hk_sync_stamp_event()), not a timestamp query: it has no address to
    * read, and a reset of the event can clear it before a copy would read it,
    * so it is never the source of a timestamp copy. */
   bool event;
};

/* A timestamp write satisfied by copying an earlier stamp: the query it
 * writes and the stamp it reads. */
struct hk_stamp_copy {
   struct agx_timestamp_req dst;
   struct agx_timestamp_req src;
};

/* Copies one recording waits with before it records them in one launch. */
#define HK_SYNC_STAMP_COPIES 64

/* Back-to-back stamps that get timestamp-only carriers of their own where
 * stamps are host-published, before the rest of the run copies the stamp of
 * the last carrier. Each carrier is one more command for the queue (and the
 * kernel's per-submission command limit); each launch of a batch of copies
 * (HK_SYNC_STAMP_COPIES) may instead wait for its source stamp to be
 * published, so a long run costs one potential hold per copy batch. A small
 * bound that keeps a run's carriers well inside one submission. */
#define HK_SYNC_STAMP_CARRIER_RUN 8

/*
 * Tile hazards. A render pass instance's load, store and resolve operations
 * only affect pixels inside its render area (Vulkan 1.4, "Render Pass Load
 * Operations" / "Render Pass Store Operations"), so two instances that write
 * pixel-disjoint parts of one attachment need no application barrier. The
 * hardware loads and stores whole tiles, however: a tile the render area only
 * partly covers is reloaded from memory and stored back whole. Two instances
 * that share such a tile race when they run concurrently -- the later one can
 * reload the tile before the earlier one stored it and then write the stale
 * pixels back -- and with per-command barriers nothing else orders them.
 *
 * Sparse multiview masks have the same hazard in the layer dimension: BG/EOT
 * reloads and stores every layer below the highest enabled view, preserving
 * inactive layers. A full X/Y area does not make those writes independent.
 * Record every attachment footprint, including complete writes that a later
 * pass may preserve. Order overlapping footprints when either pass preserves
 * pixels or layers. Complete independent writes retain no extra dependency:
 * the kernel runs the fragment work of this queue's renders in order, so the
 * later of two complete writes lands last.
 *
 * That holds between renders only. An empty clear-only instance can be done
 * as a compute fill instead (hk_optimize_empty_vdm()), and nothing orders a
 * compute job against a render but a wait. Such an instance is ordered
 * against every instance it shares a tile with, complete writes included:
 * the footprints of the layers it fills are recorded as preserving
 * (hk_sync_pass_fill()).
 * Footprints use 32x32-pixel cells, the largest tile (agx_select_tile_size); smaller tiles
 * nest inside them, so the test is conservative for every layout.
 *
 * The rule applies within a command buffer at recording, across the command
 * buffers of one submission and against this queue's earlier, possibly still
 * running submissions at submit time. Other queues and other processes are
 * not covered (see the g1fix notes).
 */
#define HK_SYNC_TILE_CELL_LOG2 5
#define HK_SYNC_MAX_PASS_FOOTPRINTS 20
#define HK_SYNC_RECENT_FOOTPRINTS 512

struct hk_sync_footprint {
   /* The hardware preserves pixels or inactive layers outside the API writes,
    * or the write is not a render (a clear done as a compute fill): either
    * way the instance needs an order against every other writer of a tile. */
   bool preserve;
   /* It does so for the area or the layers: a partly covered tile, or layers
    * a sparse view mask skips. A footprint that preserves only because it
    * loads its attachment covers whole tiles of every layer it names. */
   bool partial;
   /* True when [va_start, va_end) covers this attachment plane's complete GPU
    * VA span (data and metadata) with no sparse/external/swapchain/linear/3D
    * aliasing outside it, allowing exact overlap checks for attachment-only
    * barriers. */
   bool va_exact;
   /* True when this attachment has shader-read usage (or ALIAS_BIT), so a
    * narrowed attachment barrier (including a depth/stencil image barrier
    * batched with a pure COLOR_ATTACHMENT_OUTPUT memory barrier) must check
    * earlier renders' read_img_bloom for WAR ordering. */
   bool war_eligible;
   /* True when this attachment's VkImageLayout permits shader image reads
    * (e.g. GENERAL, FEEDBACK_LOOP, LOCAL_READ) without an intervening layout
    * transition, so narrowed COLOR_ATTACHMENT_OUTPUT barriers must check
    * earlier renders' read_img_bloom for WAR ordering. Attachment-optimal
    * layouts (COLOR_ATTACHMENT_OPTIMAL, etc.) cannot legally be sampled
    * without a transition, which att_transition_bloom records. */
   bool shader_read_layout;
   /* True for depth/stencil attachment footprints (untouched by FS2CS unless
    * is_stencil is read by read-only stencil FS2CS). */
   bool is_zs;
   /* True for stencil attachment footprints (subset of is_zs). */
   bool is_stencil;
   /* Identity of the written image; compared, never dereferenced. */
   const void *image;
   uint32_t level;
   /* Layers [layer0, layer1). */
   uint32_t layer0, layer1;
   /* Inclusive 32x32 cell bounds. */
   int32_t cx0, cx1, cy0, cy1;
   /* Complete attachment plane GPU VA span [va_start, va_end) when va_exact.
    * va_start is always plane->addr so hk_sync_image_bloom(va_start) matches
    * descriptor/barrier blooms. */
   uint64_t va_start, va_end;
   /* Optional exact subresource byte spans (data, and compression metadata
    * when split) from hk_attachment_plane_spans() for same-image overlap
    * checks. When sub_va_end > sub_va_start, footprints_overlap_att() checks
    * exact byte-span intersection instead of level/layer alone. */
   uint64_t sub_va_start, sub_va_end;
   uint64_t meta_va_start, meta_va_end;
};

/* A pass footprint and its first and last attachment-producing streams. */
struct hk_sync_pass_record {
   struct hk_sync_footprint fp;
   struct hk_cs *first, *last;
   /* Precomputed tile_bloom_mask(&fp) for O(1) rejection in
    * hk_sync_pass_footprints_done(). */
   uint64_t tile_bloom;
};

/* A footprint of an earlier submission on this queue and the queue timeline
 * point that submission signals. */
struct hk_sync_recent {
   struct hk_sync_footprint fp;
   /* Last packet touching this footprint. Stripping can only move the
    * packet earlier. Zero means the producing ordinal was not available. */
   uint64_t ordinal;
   uint64_t point;
   enum hk_sync_sq sq;
};

/*
 * G17P transfer writes that nothing orders before graphics work yet.
 *
 * Vulkan does not order a transfer before a later render pass without a
 * dependency, and G17P overlaps the two when there is none. Some
 * applications (and the CTS ray_query null_as cases) clear a resource, name
 * only a non-graphics stage in the following barrier, then use the resource
 * in a draw. Be stricter there, but only where the pass can actually access
 * what the transfer wrote: each transfer recorded outside a pass notes its
 * destination VA range and compute stream, a dependency from the transfer
 * stage into graphics drops the notes, and a render pass begin (attachments)
 * or draw (descriptors, vertex, index and indirect buffers) that may access a
 * noted range orders that stream's prefix before its graphics work. Work that
 * does not touch a noted range keeps the full overlap.
 *
 * Shaders can reach a buffer through its device address, and a transfer
 * whose destination is unknown may write anything: such notes, and writes
 * that no longer fit in the set, match every pass (xfer_any). Only one
 * command buffer is tracked, and aliasing between different resources is
 * covered only where their VA ranges overlap.
 */
#define HK_SYNC_XFER_WRITES 8

struct hk_sync_xfer_write {
   /* GPU VA range [lo, hi) the stream writes. */
   uint64_t lo, hi;
   struct hk_cs *cs;
};

/* The destination of the transfer command being recorded. */
struct hk_sync_xfer_dst {
   uint64_t lo, hi;
   uint64_t img_bloom;
   bool valid;
   bool device_address;
   bool img_bloom_known;
   bool sparse_unmapped_dst;
};

#define HK_SYNC_RECENT_VDM_ATT 64

/*
 * Exact attachment lists for renders whose pre-rasterization shaders read
 * images through descriptors the driver cannot enumerate (descriptor buffers,
 * update-after-bind, potentially aliased images: vtx_img_unsafe).
 *
 * A render records every image subresource it can write (written_atts; only
 * meaningful while atts_exact holds and the render writes no other memory,
 * the same completeness att_bloom has), and every subresource it binds as an
 * attachment in an attachment-only layout (excl_atts,
 * hk_pass_merge_layout_excludes_descriptors()). No descriptor may name such a
 * subresource while the render runs, so its pre-rasterization shaders cannot
 * read it. A read-only vertex half (no memory writes, no transform feedback,
 * no software pre-rasterization stage) therefore needs no wait on an earlier
 * render whose written subresources all lie in its excl_atts
 * (hk_sync_atts_covered_by()). Its fragment half keeps every wait, and so do
 * memory, compute and write-after-read dependencies.
 *
 * Images are compared by identity, never dereferenced, as tile-hazard
 * footprints are. Sparse, external, swapchain, AX03, non-OPTIMAL (linear or
 * modifier), multi-planar color and 3D images, as well as resolve targets, never
 * enter excl_atts. Images created with VK_IMAGE_CREATE_ALIAS_BIT enter only
 * when the pass effectively clears or stores the attachment (after masking
 * loadOp under VK_RENDERING_RESUMING_BIT and storeOp under
 * VK_RENDERING_SUSPENDING_BIT). Attachments whose effective loadOp and
 * storeOp are both NONE and sparse multiview passes also never enter
 * excl_atts.
 */
#define HK_SYNC_MAX_ATT_REFS 12

#define HK_SYNC_ATT_COLOR   (1u << 0)
#define HK_SYNC_ATT_DEPTH   (1u << 1)
#define HK_SYNC_ATT_STENCIL (1u << 2)

struct hk_sync_att_ref {
   /* Identity of the image; compared, never dereferenced. */
   const void *image;
   uint16_t level;
   /* Layers [layer0, layer1). */
   uint16_t layer0, layer1;
   uint8_t aspects;
};

struct hk_sync_att_list {
   uint8_t count;
   struct hk_sync_att_ref refs[HK_SYNC_MAX_ATT_REFS];
};

/* Adds a subresource range to list. False if it does not fit: a written list
 * is then inexact, an exclusion list merely loses the entry. */
static inline bool
hk_sync_att_list_add(struct hk_sync_att_list *list, const void *image,
                     uint32_t level, uint32_t layer0, uint32_t layer1,
                     uint8_t aspects)
{
   if (!image || !aspects || layer1 <= layer0 || level > UINT16_MAX ||
       layer1 > UINT16_MAX)
      return false;
   for (uint8_t i = 0; i < list->count; ++i) {
      struct hk_sync_att_ref *r = &list->refs[i];
      if (r->image == image && r->level == level && r->layer0 == layer0 &&
          r->layer1 == layer1) {
         r->aspects |= aspects;
         return true;
      }
   }
   if (list->count >= HK_SYNC_MAX_ATT_REFS)
      return false;
   list->refs[list->count++] = (struct hk_sync_att_ref){
      .image = image,
      .level = (uint16_t)level,
      .layer0 = (uint16_t)layer0,
      .layer1 = (uint16_t)layer1,
      .aspects = aspects,
   };
   return true;
}

static inline bool
hk_sync_att_list_union(struct hk_sync_att_list *dst,
                       const struct hk_sync_att_list *src)
{
   for (uint8_t i = 0; i < src->count; ++i) {
      const struct hk_sync_att_ref *r = &src->refs[i];
      if (!hk_sync_att_list_add(dst, r->image, r->level, r->layer0, r->layer1,
                                r->aspects))
         return false;
   }
   return true;
}

/* Whether every aspect of every layer of ref lies in one entry of list. */
static inline bool
hk_sync_att_ref_covered(const struct hk_sync_att_ref *ref,
                        const struct hk_sync_att_list *list)
{
   uint8_t rem = ref->aspects;
   for (uint8_t j = 0; j < list->count && rem; ++j) {
      const struct hk_sync_att_ref *e = &list->refs[j];
      if (e->image == ref->image && e->level == ref->level &&
          e->layer0 <= ref->layer0 && e->layer1 >= ref->layer1)
         rem &= ~e->aspects;
   }
   return rem == 0;
}

/* Keeps in dst only the entries src covers whole (a subset of the true
 * intersection). Returns whether dst changed. */
static inline bool
hk_sync_att_list_intersect(struct hk_sync_att_list *dst,
                           const struct hk_sync_att_list *src)
{
   uint8_t out = 0;
   for (uint8_t i = 0; i < dst->count; ++i) {
      if (hk_sync_att_ref_covered(&dst->refs[i], src))
         dst->refs[out++] = dst->refs[i];
   }
   const bool changed = out != dst->count;
   dst->count = out;
   return changed;
}

/* Whether excl covers every written subresource. An empty excl covers
 * nothing; an empty written list (a render that writes no attachment) is
 * covered by any non-empty excl. */
static inline bool
hk_sync_atts_covered_by(const struct hk_sync_att_list *written,
                        const struct hk_sync_att_list *excl)
{
   if (!excl->count)
      return false;
   for (uint8_t i = 0; i < written->count; ++i) {
      if (!hk_sync_att_ref_covered(&written->refs[i], excl))
         return false;
   }
   return true;
}

static inline uint64_t
hk_sync_image_bloom(uint64_t key)
{
   if (!key)
      return 0;
   uint64_t h = key;
   h ^= h >> 33;
   h *= UINT64_C(0xff51afd7ed558ccd);
   h ^= h >> 33;
   h *= UINT64_C(0xc4ceb9fe1a85ec53);
   h ^= h >> 33;
   return UINT64_C(1) << (h & 63);
}

#define HK_SYNC_MAX_VA_RANGES 32u

struct hk_sync_va_range {
   uint64_t lo;
   uint64_t hi;
};

/* Sorted, coalesced non-overlapping GPU VA half-open intervals [lo, hi).
 * When exact is false the accessed set is unknown and overlaps everything. */
struct hk_sync_va_ranges {
   struct hk_sync_va_range r[HK_SYNC_MAX_VA_RANGES];
   uint8_t count;
   bool exact;
   bool coarsened; /* At least one gap was folded into a covering range. */
};

static inline void
hk_sync_va_ranges_init_exact(struct hk_sync_va_ranges *v)
{
   v->count = 0;
   v->exact = true;
   v->coarsened = false;
}

static inline void
hk_sync_va_ranges_poison(struct hk_sync_va_ranges *v)
{
   v->count = 0;
   v->exact = false;
   v->coarsened = false;
}

static inline bool
hk_sync_va_ranges_add(struct hk_sync_va_ranges *v, uint64_t lo, uint64_t hi)
{
   if (!v->exact)
      return false;
   if (lo == hi)
      return true;
   if (!lo || lo > hi) {
      hk_sync_va_ranges_poison(v);
      return false;
   }

   unsigned i = 0;
   while (i < v->count && v->r[i].hi < lo)
      ++i;

   unsigned j = i;
   while (j < v->count && v->r[j].lo <= hi) {
      if (v->r[j].lo < lo)
         lo = v->r[j].lo;
      if (v->r[j].hi > hi)
         hi = v->r[j].hi;
      ++j;
   }

   if (j > i) {
      v->r[i].lo = lo;
      v->r[i].hi = hi;
      const unsigned merged = j - i - 1u;
      if (merged > 0) {
         for (unsigned k = j; k < v->count; ++k)
            v->r[k - merged] = v->r[k];
         v->count -= (uint8_t)merged;
      }
      return true;
   }

   if (v->count >= HK_SYNC_MAX_VA_RANGES) {
      /* Preserve soundness (exact = true) by coalescing the two adjacent
       * intervals with the smallest VA gap across the sorted intervals.
       * The resulting set is a conservative superset of all added intervals
       * and can only preserve barriers, never drop one. */
      v->coarsened = true;
      struct hk_sync_va_range tmp[HK_SYNC_MAX_VA_RANGES + 1];
      for (unsigned k = 0; k < i; ++k)
         tmp[k] = v->r[k];
      tmp[i] = (struct hk_sync_va_range){lo, hi};
      for (unsigned k = i; k < HK_SYNC_MAX_VA_RANGES; ++k)
         tmp[k + 1] = v->r[k];

      unsigned best = 0;
      uint64_t best_gap = tmp[1].lo - tmp[0].hi;
      for (unsigned p = 1; p < HK_SYNC_MAX_VA_RANGES; ++p) {
         const uint64_t gap = tmp[p + 1].lo - tmp[p].hi;
         if (gap < best_gap) {
            best_gap = gap;
            best = p;
         }
      }
      tmp[best].hi = tmp[best + 1].hi;
      for (unsigned k = 0; k <= best; ++k)
         v->r[k] = tmp[k];
      for (unsigned k = best + 1; k < HK_SYNC_MAX_VA_RANGES; ++k)
         v->r[k] = tmp[k + 1];
      return true;
   }
   for (unsigned k = v->count; k > i; --k)
      v->r[k] = v->r[k - 1];
   v->r[i].lo = lo;
   v->r[i].hi = hi;
   v->count++;
   return true;
}

static inline bool
hk_sync_va_ranges_add_size(struct hk_sync_va_ranges *v, uint64_t addr,
                           uint64_t size)
{
   if (!v->exact)
      return false;
   if (!size)
      return true;
   uint64_t hi = 0;
   if (!addr || __builtin_add_overflow(addr, size, &hi)) {
      hk_sync_va_ranges_poison(v);
      return false;
   }
   return hk_sync_va_ranges_add(v, addr, hi);
}

static inline void
hk_sync_va_ranges_merge(struct hk_sync_va_ranges *dst,
                        const struct hk_sync_va_ranges *src)
{
   if (!dst->exact || !src->exact) {
      hk_sync_va_ranges_poison(dst);
      return;
   }
   dst->coarsened |= src->coarsened;
   for (unsigned i = 0; i < src->count; ++i) {
      if (!hk_sync_va_ranges_add(dst, src->r[i].lo, src->r[i].hi))
         return;
   }
}

static inline bool
hk_sync_va_ranges_overlap(const struct hk_sync_va_ranges *a,
                          const struct hk_sync_va_ranges *b)
{
   if (!a->exact || !b->exact)
      return true;
   unsigned i = 0, j = 0;
   while (i < a->count && j < b->count) {
      if (a->r[i].hi <= b->r[j].lo)
         ++i;
      else if (b->r[j].hi <= a->r[i].lo)
         ++j;
      else
         return true;
   }
   return false;
}

/* An unordered read or write must not share even the last cache line of
 * another access. Ranges are non-empty and half-open, so compare the line
 * of the last byte without rounding the exclusive end past UINT64_MAX.
 * Non-empty entries in r[0..n-1] must be sorted by non-decreasing lo; any
 * unsorted input fails closed (returns true). */
static inline bool
hk_sync_va_ranges_overlap_cl_array(const struct hk_sync_va_ranges *a,
                                   const struct hk_sync_va_range *r, unsigned n)
{
   if (!a->exact)
      return true;
   if (n && !r)
      return true;
   unsigned i = 0, j = 0;
   uint64_t prev_lo = 0;
   while (j < n) {
      if (r[j].lo == r[j].hi) {
         ++j;
         continue;
      }
      if (!r[j].lo || r[j].lo > r[j].hi)
         return true;
      if (r[j].lo < prev_lo)
         return true;
      if (i >= a->count) {
         prev_lo = r[j].lo;
         ++j;
         continue;
      }
      if ((a->r[i].hi - 1) / 128 < r[j].lo / 128)
         ++i;
      else if ((r[j].hi - 1) / 128 < a->r[i].lo / 128) {
         prev_lo = r[j].lo;
         ++j;
      } else
         return true;
   }
   return false;
}

static inline bool
hk_sync_va_ranges_overlap_cl(const struct hk_sync_va_ranges *a,
                             const struct hk_sync_va_ranges *b)
{
   return !a->exact || !b->exact ||
          hk_sync_va_ranges_overlap_cl_array(a, b->r, b->count);
}

static inline bool
hk_sync_va_ranges_overlap_4b(const struct hk_sync_va_ranges *a,
                             const struct hk_sync_va_ranges *b)
{
   if (!a->exact || !b->exact)
      return true;
   unsigned i = 0, j = 0;
   while (i < a->count && j < b->count) {
      const uint64_t alo = a->r[i].lo / 4;
      const uint64_t ahi = (a->r[i].hi - 1) / 4;
      const uint64_t blo = b->r[j].lo / 4;
      const uint64_t bhi = (b->r[j].hi - 1) / 4;
      if (ahi < blo)
         ++i;
      else if (bhi < alo)
         ++j;
      else
         return true;
   }
   return false;
}

#define HK_SYNC_MAX_DEFERRED_BUF_SETS 16u

#define HK_SYNC_BUF_KIND_UBO  (1u << 0)
#define HK_SYNC_BUF_KIND_SSBO (1u << 1)
#define HK_SYNC_BUF_KIND_ALL  (HK_SYNC_BUF_KIND_UBO | HK_SYNC_BUF_KIND_SSBO)

struct hk_sync_deferred_buf_set {
   const struct hk_descriptor_set *set;
   uint64_t alloc_id;
   uint64_t ssbo_binding_mask;
   uint32_t stage_mask;
   uint8_t buf_kind_mask;
};

struct hk_sync_deferred_buf_sets {
   uint8_t count;
   struct hk_sync_deferred_buf_set e[HK_SYNC_MAX_DEFERRED_BUF_SETS];
};

static inline bool
hk_sync_deferred_buf_sets_add(struct hk_sync_deferred_buf_sets *dst,
                              const struct hk_descriptor_set *set,
                              uint64_t alloc_id, uint32_t stage_mask,
                              uint8_t buf_kind_mask,
                              uint64_t ssbo_binding_mask)
{
   if (!dst || !set || !alloc_id || !stage_mask || !buf_kind_mask)
      return false;
   const uint64_t eff_ssbo_mask =
      (buf_kind_mask & HK_SYNC_BUF_KIND_SSBO) ? ssbo_binding_mask : 0ull;
   for (unsigned i = 0; i < dst->count; ++i) {
      if (dst->e[i].set == set && dst->e[i].alloc_id == alloc_id &&
          dst->e[i].stage_mask == stage_mask) {
         dst->e[i].buf_kind_mask |= buf_kind_mask;
         dst->e[i].ssbo_binding_mask |= eff_ssbo_mask;
         return true;
      }
   }
   if (dst->count >= HK_SYNC_MAX_DEFERRED_BUF_SETS)
      return false;
   dst->e[dst->count++] = (struct hk_sync_deferred_buf_set){
      .set = set,
      .alloc_id = alloc_id,
      .ssbo_binding_mask = eff_ssbo_mask,
      .stage_mask = stage_mask,
      .buf_kind_mask = buf_kind_mask,
   };
   return true;
}

static inline bool
hk_sync_deferred_buf_sets_merge(struct hk_sync_deferred_buf_sets *dst,
                                const struct hk_sync_deferred_buf_sets *src)
{
   if (!dst || !src)
      return false;
   for (unsigned i = 0; i < src->count; ++i) {
      if (!hk_sync_deferred_buf_sets_add(dst, src->e[i].set,
                                         src->e[i].alloc_id,
                                         src->e[i].stage_mask,
                                         src->e[i].buf_kind_mask,
                                         src->e[i].ssbo_binding_mask))
         return false;
   }
   return true;
}

#define HK_SYNC_MAX_DEFERRED_IMG_SETS 32u

struct hk_sync_deferred_img_set {
   const struct hk_descriptor_set *set;
   uint64_t alloc_id;
};

struct hk_sync_deferred_img_sets {
   uint8_t count;
   struct hk_sync_deferred_img_set e[HK_SYNC_MAX_DEFERRED_IMG_SETS];
};

static inline bool
hk_sync_deferred_img_sets_add(struct hk_sync_deferred_img_sets *dst,
                              const struct hk_descriptor_set *set,
                              uint64_t alloc_id)
{
   if (!dst || !set || !alloc_id)
      return false;
   for (unsigned i = 0; i < dst->count; ++i) {
      if (dst->e[i].set == set && dst->e[i].alloc_id == alloc_id)
         return true;
   }
   if (dst->count >= HK_SYNC_MAX_DEFERRED_IMG_SETS)
      return false;
   dst->e[dst->count++] = (struct hk_sync_deferred_img_set){
      .set = set,
      .alloc_id = alloc_id,
   };
   return true;
}

static inline bool
hk_sync_deferred_img_sets_merge(struct hk_sync_deferred_img_sets *dst,
                                const struct hk_sync_deferred_img_sets *src)
{
   if (!dst || !src)
      return false;
   for (unsigned i = 0; i < src->count; ++i) {
      if (!hk_sync_deferred_img_sets_add(dst, src->e[i].set,
                                         src->e[i].alloc_id))
         return false;
   }
   return true;
}

struct hk_sync_vdm_att {
   uint64_t ordinal;
   uint64_t att_bloom;
   /* hk_sync_stream::read_img_bloom. */
   uint64_t read_img_bloom;
   /* Union of hk_image_type_att_dims() across attachments written by this
    * render (0 means unknown / conservative HK_IMG_DIM_ALL). */
   uint8_t att_img_dims;
   /* The render's written_atts are complete (atts_exact, no memory writes). */
   bool atts_exact;
   /* The render was of kind HK_SYNC_GFX_MEM when it was submitted. */
   bool writes_memory;
   /* The render ran a real (non-null) fragment shader or meta fragment pass. */
   bool has_fs;
   /* Safe for a buffer-only compute stream to wait on this render's TA stage
    * alone: no fragment shader, no external memory writes, exact attachments,
    * no queries/timestamps/aliases/transitions. */
   bool ta_demote_safe;
   struct hk_sync_att_list written_atts;
};

#define HK_SYNC_RECENT_CDM 64

struct hk_sync_cdm_rec {
   uint64_t ordinal;
   /* Highest VDM ordinal this CDM command depended on (for transitive
    * VDM -> CDM -> VDM execution-chain checks in ta_compute_images()). */
   uint64_t vdm_wait;
   /* Bloom of optimal storage images written when pure_opt_img is true
    * (UINT64_MAX if unknown/unsafe). */
   uint64_t write_img_bloom;
   /* Device image_va_alias_gen at the time write_img_bloom was captured;
    * if image_va_alias_gen advances before a later VDM submit checks this
    * record, write_img_bloom is treated conservatively as UINT64_MAX. */
   uint64_t write_img_alias_gen;
   /* Bitmask of enum hk_img_dim_bits written when pure_opt_img is true. */
   uint8_t write_img_dims;
   /* True only when every launch in the CDM stream was positively proven to
    * write exclusively non-buffer VkImages via writes_optimal_images_only,
    * with no queries, timestamps, transitions, heap resets, or host flushes. */
   bool pure_opt_img;
};

/* The resolved fields of one occurrence of a stream in a submission. */
struct hk_sync_resolved {
   uint32_t index;
   uint16_t barrier[HK_SYNC_NUM_SQ];
   uint16_t barrier_ta[HK_SYNC_NUM_SQ];
   uint64_t prior[HK_SYNC_NUM_SQ];
   uint64_t prior_ta[HK_SYNC_NUM_SQ];
   bool ta_split;
};

/* Per-stream state, embedded in hk_cs. */
struct hk_sync_stream {
   /* Recording order. Equal to list order for every pair the tracking
    * compares: a pre-graphics stream takes the number reserved just below
    * its render so it sorts before it, where the list places it. Multiple
    * pre-graphics streams ahead of the same render break ties by pre_seq. */
   uint32_t seq;
   uint32_t pre_seq;
   uint32_t pre_count;

   /* The latest HK_SYNC_GFX_MEM stream on this stream's subqueue recorded
    * before it. */
   struct hk_cs *prev_mem;

   /* Position in the finalized recording's stream list, for simultaneous use. */
   uint32_t submit_slot;

   /* Single-use submission scratch. Simultaneous use keeps this on the queue. */
   struct hk_sync_resolved resolved;

   uint16_t kind;
   /* Render stream had an optimal VK_IMAGE_CREATE_ALIAS_BIT attachment whose
    * memory had no buffer binding at record time. Upgraded to HK_SYNC_GFX_MEM
    * at submit if hk_device::buffer_alias_mem_gen advanced since recording. */
   bool alias_image_render;
   /* Render stream executed a non-null fragment shader (or meta/transfer
    * fragment work). */
   bool has_fs;
   /* Compute stream reads or writes any VkImage (or conservatively could via
    * ray traversal, transfer, or meta work). */
   bool reads_images;
   bool writes_images;

   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   /* For a compute stream: direct VDM dependency recorded by a TA-only
    * graphics->compute barrier (e.g. VERTEX_SHADER -> COMPUTE_SHADER). */
   struct hk_sync_dep dep_cdm_vdm_ta;

   /* For a render: what its vertex (tiling) half needs, a subset of dep
    * without the fragment-only requirements (HK_SYNC_GFX_FRAG). Tile
    * hazards stay in it: starting tiling ahead of them corrupts the shared
    * tile. Resolved like dep into barrier_ta/prior_ta; ta_split when they
    * differ from barrier/prior. */
   struct hk_sync_dep dep_ta[HK_SYNC_NUM_SQ];

   /* For a render: it draws with a pre-rasterization shader that reads
    * images, so its vertex half also waits on HK_SYNC_GFX_IMG, as of the
    * dependency epoch vtx_images_epoch. When !vtx_img_unsafe, vtx_img_bloom
    * holds the bloom filter of image plane GPU VAs read by vertex shaders
    * so VDM waits only on renders whose att_bloom intersects it. */
   bool vtx_images;
   bool vtx_img_unsafe;
   /* Pre-rasterization work writes external memory or transform feedback: its
    * vertex half requires full execution ordering against all earlier graphics
    * barriers (HK_SYNC_GFX_IMG | HK_SYNC_GFX_FRAG), including buffer-only
    * barriers that may protect a write-after-read hazard. */
   bool vtx_exec;
   /* For a render: it draws with a pre-rasterization stage that may read or
    * write external memory (SSBO/BDA/texel-buffer/image/XFB/SW stage), vertex
    * or index buffers (attribs_read != 0 or indexed draw), or UBOs
    * (reads_ubo), so its vertex half joins the corresponding HK_SYNC_GFX_VTX_*
    * classes as of their recorded epochs. */
   bool vtx_mem;
   bool vtx_vb;
   bool vtx_ubo;
   /* For a render: it issues an indirect draw or uses conditional rendering,
    * so its vertex half joins req_vtx_indirect (narrowed DRAW_INDIRECT /
    * CONDITIONAL_RENDERING barriers) as of vtx_indirect_epoch. */
   bool vtx_indirect;
   bool vtx_vb_checked;
   bool vtx_ib_checked;
   bool vtx_ind_checked;
   uint16_t dep_ta_img_prior;
   uint16_t dep_ta_cdm_img_prior;
   uint32_t vtx_vb_def_mask;
   uint32_t vtx_ind_def_mask;
   uint32_t vtx_images_epoch;
   uint32_t vtx_mem_epoch;
   uint32_t vtx_vb_epoch;
   uint32_t vtx_ubo_epoch;
   uint32_t vtx_indirect_epoch;
   uint32_t vtx_vb_def_gen;
   uint32_t vtx_ind_def_gen;
   /* Last VB generation / IB range / indirect range already scanned against
    * def_buf_barriers[] at vtx_vb_def_gen / vtx_ind_def_gen so unchanged
    * non-overlapping draws skip re-entering the range scan. */
   uint64_t vtx_vb_checked_gen;
   uint64_t vtx_ib_checked_addr;
   uint64_t vtx_ib_checked_range;
   uint64_t vtx_ind_checked_addr;
   uint64_t vtx_ind_checked_size;
   uint64_t att_bloom;
   uint64_t vtx_img_bloom;
   uint64_t xfer_img_bloom;
   /* Bitmask of enum hk_img_dim_bits for attachments written by a VDM render
    * (0 means unknown / conservative HK_IMG_DIM_ALL). */
   uint8_t att_img_dims;
   /* Bitmask of enum hk_img_dim_bits read by pre-rasterization shaders in a
    * VDM render (0 while !vtx_images, or unknown -> HK_IMG_DIM_ALL). */
   uint8_t vtx_img_dims;
   /* Latest intra-CB VDM stream skipped solely by dimension disjointness in
    * vertex_images_readonly_apply(); restored at submit if cross-type image
    * aliasing occurred after recording. */
   struct hk_cs *vtx_dim_vdm_fallback;
   /* Pure optimal-image CDM write tracking: when !cdm_pure_opt_img_poisoned
    * and cdm_pure_opt_img_cmds == cs->stats.cmds (> 0), every launch in this
    * CDM stream writes only non-buffer VkImages of cdm_write_img_dims (and
    * plane VA bloom cdm_write_img_bloom when non-zero and != UINT64_MAX). */
   uint32_t cdm_pure_opt_img_cmds;
   uint64_t cdm_write_img_bloom;
   uint8_t cdm_write_img_dims;
   bool cdm_pure_opt_img_poisoned;
   /* Exact CDM image access bloom tracking (reads + writes): when
    * cdm_img_access_cmds == cs->stats.cmds, every launch in this CDM stream
    * recorded its accessed-image bloom in cdm_img_access_bloom; otherwise
    * any unrecorded launch (meta, transfer, FS2CS, AS build, RT) makes the
    * effective bloom UINT64_MAX. */
   uint32_t cdm_img_access_cmds;
   uint64_t cdm_img_access_bloom;
   /* Submit-time UAB compute image access tracking, kept separate from
    * cdm_img_access_bloom/cdm_img_access_cmds so existing sync DAG ordering
    * remains unchanged. When !cdm_access_uab_poisoned and
    * cdm_img_access_cmds == cs->stats.cmds, cdm_access_uab_base_bloom holds
    * the exact non-UAB bloom and cdm_access_uab_img_sets lists the eligible
    * compute UAB sets whose monotonic blooms are resolved at submit time. */
   uint64_t cdm_access_uab_base_bloom;
   struct hk_sync_uab_set_list {
      struct hk_sync_uab_set_entry {
         const struct hk_descriptor_set *set;
         uint64_t alloc_id;
      } entries[8];
      uint8_t count;
      bool overflowed;
   } cdm_access_uab_img_sets;
   bool cdm_access_uab_poisoned;
   /* For a render: its vertex half takes every HK_SYNC_GFX_IMG wait, never
    * narrowed by excl_atts: set by hk_sync_vertex_images() and
    * hk_sync_vertex_exec() (memory writes, transform feedback, software
    * pre-rasterization stages, or a full wait for another reason). */
   bool vtx_img_full;
   /* Exact attachment lists (see struct hk_sync_att_list): written_atts is
    * complete when atts_exact holds and the stream is no memory writer;
    * excl_atts are the subresources every pass instance of the stream binds
    * in an attachment-only layout. */
   bool atts_exact;
   struct hk_sync_att_list written_atts;
   struct hk_sync_att_list excl_atts;
   /* Bloom of images read by graphics shaders in this render stream (or
    * UINT64_MAX when descriptor buffers, update-after-bind images, or
    * potentially aliased/unsafe images are read), used to preserve WAR
    * execution ordering across narrowed COLOR_ATTACHMENT_OUTPUT barriers. */
   uint64_t read_img_bloom;
   /* Memoized descriptor generation (desc->non_dynbuf_generation + 1, or 0
    * when not yet scanned) whose non-push/non-dynbuf sets have already been
    * folded into read_img_bloom on this render stream, plus the deferred
    * image-barrier generation (cmd->sync.def_img_barrier_gen + 1) already
    * checked against read_img_bloom for fragment-stage draws. */
   uint64_t read_img_desc_gen;
   uint32_t read_img_def_gen;
   uint16_t read_img_sets_scanned;

   /* A layout transition the driver records as work
    * (brl_sync_transition_begin()), or a stream one was merged into: a
    * submission adds to its requirement the requirements earlier command
    * buffers carry into brl_carry, the classes of the transition's first
    * scope (barrier chains), instead of those of the stream's own classes.
    * Its transfer class orders it after earlier transfer work, not after
    * what earlier dependencies ask of later transfer work. */
   bool brl_transition;
   uint16_t brl_carry;
   /* Pre-rasterization helpers in a depth-only render do not access
    * spilled color attachments on behalf of the fragment stages. */
   bool depth_only_pre_gfx;
   /* Pure robust-index repair pre-graphics stream: reads only draw-indirect
    * and index buffers and writes only driver-owned VDM / scratch / heap
    * memory, never attachments or images. Fragment-only (HK_SYNC_GFX_FRAG)
    * and image-only (HK_SYNC_GFX_IMG) dependencies stay on the render itself
    * unless non-robust-index pre-graphics work later enters this stream. */
   bool robust_index_pre_gfx;
   /* Pure GPU indirect-VDM build pre-graphics stream: reads only draw-indirect
    * and count buffers and writes driver-owned VDM / Ioto memory, never
    * attachments or images. Fragment-only (HK_SYNC_GFX_FRAG) and image-only
    * (HK_SYNC_GFX_IMG) dependencies stay on the render itself unless other
    * pre-graphics work later enters this stream. */
   bool indirect_vdm_pre_gfx;
   /* Pre-graphics CDM stream created while no active pre-rasterization stage
    * reads images or writes external memory and the tilebuffer does not spill:
    * HK_SYNC_GFX_IMG is omitted from its carried requirements unless upgraded
    * by hk_sync_vertex_images() / hk_sync_vertex_exec(). */
   bool pre_gfx_no_img_sync;
   /* 1..HK_HEAP_SLOTS when this stream belongs to a geometry-heap slot pass. */
   uint8_t heap_slot;
   /* Pure ring-heap-slot reset post-graphics stream: carries no application
    * work, queries, markers, or timestamps, so barriers do not wait on it and
    * submission can defer it behind disjoint-slot CDM work. */
   bool heap_reset_only;
   /* Render stream whose attachment footprints have exact VA coverage and no
    * non-attachment writes, queries, or events, so a pure
    * COLOR_ATTACHMENT_OUTPUT -> COLOR_ATTACHMENT_OUTPUT memory barrier only
    * orders later renders whose attachments overlap its attachments or read
    * images. */
   bool att_exact;
   /* Watermark deferred from pure color-attachment-only barriers when this
    * render started, applied retroactively if an in-pass query/timestamp
    * requires execution ordering. */
   struct hk_cs *att_barrier_fallback;
   /* Deferred compute -> graphics read-only image barrier watermark saved when
    * this render started so submit-time alias_att_bloom_stale degrades
    * tracked-ALIAS_BIT cdm_ro_img_barriers[] safely to full waits. */
   struct hk_sync_dep cdm_ro_fallback;
   /* hk_sync_state::barrier_skip when this graphics stream was created or last
    * continued (hk_sync_merge_rendering()): the stream waits for the part of
    * it that its attachments conflict with, and for all of it once it writes
    * other memory (hk_sync_note_memory_write()). */
   struct hk_cs *skip_fallback[HK_SYNC_NUM_SQ];
   /* Render-start USC cache invalidate bit was cleared in place because an
    * ordered earlier render in this command buffer already invalidated USC
    * with no intervening memory writes or compute streams. */
   bool usc_inval_elided;
   /* The earlier render stream whose render-start USC invalidate this stream's
    * elision relied on (NULL unless usc_inval_elided is true). */
   struct hk_cs *usc_inval_anchor;
   /* Latest intra-CB CDM cut, GFX_MEM VDM cut, prior wait masks, and submit
    * carry-kind masks provably ordered before this VDM stream's fragment (3D)
    * completion, and before its tiling (TA) start (where bit 3 USC invalidate
    * executes). */
   struct hk_cs *frag_cdm_covered;
   struct hk_cs *ta_cdm_covered;
   struct hk_cs *frag_vdm_mem_covered;
   uint16_t frag_prior_covered[HK_SYNC_NUM_SQ];
   uint16_t ta_prior_covered[HK_SYNC_NUM_SQ];
   uint16_t frag_carry_covered;
   uint16_t ta_carry_covered;
   /* A render packet can use several disjoint slots in one VDM stream. */
   uint8_t packed_heap_slots;
   /* Deferred graphics-scoped leading timestamp metadata: recorded when
    * hk_sync_resolve_lead_ts() kept lead_ts on vtx_end (e.g. to preserve
    * cross-CB render-pack eligibility on a LOAD pass or when pre_gfx streams
    * precede the render). Submit-time detachment uses this immutable snapshot
    * to emit a preceding barrier-only CDM carrier and restore dep_ta without
    * mutating the recorded command buffer. Cleared by any later dep_ta edit. */
   bool lead_ts_defer;
   uint16_t lead_ts_prior[HK_SYNC_NUM_SQ];
   uint16_t lead_ts_saved_dep_ta_prior[HK_SYNC_NUM_SQ];
   uint64_t lead_ts_saved_dep_ta_bloom[HK_SYNC_NUM_SQ];
};

/* Heavy geometry render threshold for detaching a graphics-scoped leading
 * timestamp onto a preceding compute carrier so TA can overlap earlier FRAG.
 * Keeps 0-draw clears and small/fullscreen passes on vtx_end without adding a
 * VDM->CDM->VDM hop. */
#define HK_SYNC_LEAD_TS_DETACH_DRAWS 32u

static inline uint16_t
hk_sync_stream_vtx_gates(const struct hk_sync_stream *stream)
{
   return (stream->vtx_mem ? HK_SYNC_GFX_VTX_MEM : 0) |
          (stream->vtx_vb ? HK_SYNC_GFX_VTX_VB : 0) |
          (stream->vtx_ubo ? HK_SYNC_GFX_VTX_UBO : 0);
}

static inline void
hk_sync_reset_vtx_range_checked(struct hk_sync_stream *stream)
{
   stream->vtx_vb_checked = false;
   stream->vtx_ib_checked = false;
   stream->vtx_ind_checked = false;
}

static inline uint8_t
hk_image_type_dim_bit(VkImageType type)
{
   switch (type) {
   case VK_IMAGE_TYPE_1D:
      return HK_IMG_DIM_1D;
   case VK_IMAGE_TYPE_2D:
      return HK_IMG_DIM_2D;
   case VK_IMAGE_TYPE_3D:
      return HK_IMG_DIM_3D;
   default:
      return HK_IMG_DIM_ALL;
   }
}

/* Dimension mask covered by a VDM render attachment of VkImageType `type`.
 * A 3D image may be attached through 2D/2D_ARRAY slice views, so treat any 3D
 * attachment as covering both 3D and 2D reads. */
static inline uint8_t
hk_image_type_att_dims(VkImageType type)
{
   switch (type) {
   case VK_IMAGE_TYPE_1D:
      return HK_IMG_DIM_1D;
   case VK_IMAGE_TYPE_2D:
      return HK_IMG_DIM_2D;
   case VK_IMAGE_TYPE_3D:
      return HK_IMG_DIM_3D | HK_IMG_DIM_2D;
   default:
      return HK_IMG_DIM_ALL;
   }
}

/* The exclusion proof (struct hk_sync_att_list) applies to a render: a
 * read-only vertex half with a non-empty exclusion list. */
static inline bool
hk_sync_stream_excl_ok(const struct hk_sync_stream *stream)
{
   return !stream->vtx_img_full && !stream->vtx_exec && stream->excl_atts.count;
}

/* Whether a read-only vertex half knows a proper subset of image dimensions
 * (e.g. 3D-only VS) so disjoint-dimension renders and pure-image CDM streams
 * can be skipped on TA. */
static inline bool
hk_sync_stream_dim_ok(const struct hk_sync_stream *stream)
{
   return !stream->vtx_img_full && !stream->vtx_exec &&
          stream->vtx_img_dims != 0 &&
          stream->vtx_img_dims != HK_IMG_DIM_ALL;
}

static inline bool
hk_sync_stream_readonly_ta_ok(const struct hk_sync_stream *stream)
{
   return hk_sync_stream_excl_ok(stream) || hk_sync_stream_dim_ok(stream);
}

/* For a 3D transfer render (HK_SYNC_XFER without HK_SYNC_GFX, e.g. meta
 * blit/resolve/clear renders), the vertex/tiling half only projects the
 * driver-uploaded blit quad while the transfer source read and destination
 * write execute in the fragment/attachment half. When stage-prefix splitting
 * is available (image_class), omit HK_SYNC_XFER from the vertex half so TA
 * overlaps prior transfer producers while FRAG still waits on HK_SYNC_XFER. */
static inline uint16_t
hk_sync_render_ta_kind(uint16_t kind, bool image_class)
{
   if (image_class && (kind & HK_SYNC_XFER) && !(kind & HK_SYNC_GFX))
      return kind & ~HK_SYNC_XFER;
   return kind;
}

static inline uint16_t
hk_sync_stream_carry(const struct hk_sync_stream *stream, uint16_t kind)
{
   if (stream->brl_transition)
      return stream->brl_carry;

   uint16_t carry = hk_sync_full_kinds(kind);
   if (stream->depth_only_pre_gfx)
      carry &= ~HK_SYNC_GFX_FRAG;
   if (stream->robust_index_pre_gfx || stream->indirect_vdm_pre_gfx)
      carry &= ~(HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
   if (stream->pre_gfx_no_img_sync)
      carry &= ~HK_SYNC_GFX_IMG;
   return carry;
}

#define HK_HEAP_SLOTS 8u

static inline uint8_t
hk_sync_heap_slots(const struct hk_sync_stream *sync)
{
   return sync->packed_heap_slots |
          (sync->heap_slot ? (1u << (sync->heap_slot - 1)) : 0);
}

#define HK_SYNC_FRAG_IMG_BARRIERS 16

struct hk_sync_frag_img_barrier {
   struct hk_cs *vdm_cut;
   uint64_t img_bloom;
   bool vtx_img;
};

#define HK_SYNC_CDM_RO_IMG_BARRIERS 16

#define HK_SYNC_CDM_RO_STAGE_FRAG (1u << 0)
#define HK_SYNC_CDM_RO_STAGE_VTX  (1u << 1)
#define HK_SYNC_CDM_RO_STAGE_ALL  (HK_SYNC_CDM_RO_STAGE_FRAG | HK_SYNC_CDM_RO_STAGE_VTX)

struct hk_sync_cdm_ro_img_barrier {
   struct hk_cs *cdm_cut;
   uint64_t img_bloom;
   /* Exact non-aliased single-plane GPU VA when this slot tracks one image,
    * or 0 when multiple images collided/coalesced into this slot. */
   uint64_t img_va;
   /* For explicit COMPUTE -> graphics shader-read image barriers
    * (has_gfx_exec == true): union of effective cdm_img_access_bloom across
    * unwaited in-CB CDM streams up to cdm_cut (or UINT64_MAX if unknown),
    * plus img_bloom. Used to preserve Vulkan WAR/WAW execution ordering when
    * a later render writes an attachment that compute read or wrote. 0 for
    * omitting-gfx heuristic entries (no graphics execution scope). */
   uint64_t war_bloom;
   uint16_t cdm_prior;
   uint8_t pending_stages;
   bool has_gfx_exec;
};

#define HK_SYNC_MAX_DEF_BUF_BARRIERS 32

#define HK_SYNC_DEF_BUF_VB       (1u << 0)
#define HK_SYNC_DEF_BUF_INDIRECT (1u << 1)

/* Deferred per-VA-range VkBufferMemoryBarrier2 targeting vertex/index input
 * and/or indirect/conditional-render argument reads. Stays deferred until a
 * draw binds an overlapping VB/IB or reads an overlapping indirect/predicate
 * range, a complex pre-raster draw or pre_gfx helper runs, the table
 * overflows, or hk_sync_fold_def_buf_barriers() folds it at CB end. */
struct hk_sync_def_buf_barrier {
   uint64_t lo, hi;
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   uint8_t flags;
};

/* Per-command-buffer state. */
struct hk_sync_state {
   uint32_t next_seq;

   /* Latest stream of each kind on each subqueue, and the latest stream of
    * any kind. */
   struct hk_cs *last[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];
   struct hk_cs *last_any[HK_SYNC_NUM_SQ];

   /* What the next stream of each kind must wait on. Monotonic: a barrier's
    * second scope covers every later command. This is also the command
    * buffer's tail requirement, applied to later command buffers of the same
    * submission at queue submit. */
   struct hk_sync_dep req[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];
   /* Narrowed DRAW_INDIRECT / CONDITIONAL_RENDERING vertex-half requirement
    * for renders that actually issue indirect draws or conditional rendering
    * (hk_sync_stream::vtx_indirect), kept separate from HK_SYNC_GFX_INDIRECT
    * (which tracks ALL_GRAPHICS -> indirect compute dispatch chains). */
   struct hk_sync_dep req_vtx_indirect[HK_SYNC_NUM_SQ];
   /* Direct VDM TA-only requirement for compute streams from barriers whose
    * graphics source scope is strictly pre-raster/vertex-input (e.g.
    * VERTEX_SHADER -> COMPUTE_SHADER). Chained VDM writers and CDM writers
    * stay in req[HK_SYNC_IDX_COMPUTE]. */
   struct hk_sync_dep req_cdm_vdm_ta;

   /* A self-dependency has both scopes inside the current pass instance.
    * Software graphics stages execute on CDM, so it must order those streams
    * too, without becoming a requirement on work after the pass.
    * pass_req_mask tracks which kinds in pass_req[] are non-zero. */
   struct hk_sync_dep pass_req[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];
   struct hk_sync_dep pass_req_vtx_indirect[HK_SYNC_NUM_SQ];
   uint16_t pass_req_mask;
   /* Superset bitmasks of non-empty rows in last[][sq] and req[][sq] when
    * masks_tracked is true (set by hk_sync_reset()). Zero-initialized test
    * fixtures leave masks_tracked false and fall back to scanning all kinds. */
   uint16_t last_mask[HK_SYNC_NUM_SQ];
   uint16_t req_mask[HK_SYNC_NUM_SQ];
   bool masks_tracked;
   uint32_t pass_start_seq;

   /* Union of image-barrier blooms that raised req[HK_SYNC_GFX_IMG][CDM] (and
    * pass_req[HK_SYNC_GFX_IMG][CDM]). Zero if none, UINT64_MAX if unclassified
    * or unsafe. Used by hk_sync_vertex_images_bloom() to avoid stalling TA on
    * compute/transfer image barriers targeting disjoint images. */
   uint64_t cdm_img_bloom;
   uint64_t pass_cdm_img_bloom;

   /* Dependencies added to every stream created while set. Used for the
    * driver's own passes that continue a render (resolves). */
   struct hk_sync_dep internal[HK_SYNC_NUM_SQ];
   bool internal_active;

   /* Render pass instance bookkeeping. */
   bool in_pass;
   bool resume_pending;
   bool heap_pass;
   struct hk_cs *pass_vdm;
   struct hk_cs *in_pass_marker_cs;

   /* The open general compute stream must be re-validated against the
    * requirements before it receives more work. */
   bool cs_check_pending;

   /* Incremented by every operation that changes recorded dependencies or
    * stream bookkeeping. A reader that cached a decision about the tracked
    * state compares it to know whether anything happened since. */
   uint32_t epoch;

   /* Incremented by every hk_sync_write_timestamp(). Unlike stamp_copy_count
    * it does not go back when a batch of copies launches. */
   uint32_t timestamp_writes;

   /* A meta helper selected an exact stream; do not replace it. */
   bool pin_cs;

   /* Kind for streams created now. 0 infers from the recording context. */
   uint16_t kind_override;

   /* The dispatch being recorded reads indirect parameters or a predicate of
    * the application (HK_SYNC_GFX_INDIRECT). Set for the whole command, so that
    * the launches that prepare its grid and its own go to the same stream. */
   bool indirect;
   bool oq_single_render_post_gfx;
   bool heap_reset_recording;

   /* Depth of transfer entry points on the stack. */
   uint16_t xfer_depth;

   /* G17P transfer writes not yet ordered before graphics (see
    * hk_sync_xfer_write): the destination of the transfer being recorded,
    * the count of noted writes (stored in xfer_writes[] at the tail), and the
    * latest stream with a write any graphics work may access. xfer_version
    * changes whenever the notes do. */
   struct hk_sync_xfer_dst xfer_dst;
   uint8_t xfer_write_count;
   struct hk_cs *xfer_any;
   /* Bounding VA range [xfer_min_lo, xfer_max_hi) across xfer_writes[] (0..0
    * when xfer_write_count == 0) and the latest stream across all pending
    * transfer writes (both xfer_writes[] and xfer_any). */
   uint64_t xfer_min_lo;
   uint64_t xfer_max_hi;
   struct hk_cs *xfer_latest_cs;
   uint32_t xfer_version;

   /* Draw-state slices the last draw-time check found no noted write in:
    * each slice stays valid independently while xfer_version and that
    * slice's resource identity are unchanged (hk_cmd_draw.c). */
   struct {
      uint32_t desc_version;
      uint32_t vb_version;
      uint32_t index_version;
      bool desc_valid;
      bool vb_valid;
      bool index_valid;
      uint64_t descriptors;
      uint64_t vertex_buffers;
      uint64_t index_addr;
      uint64_t index_range;
   } xfer_clean;

   /* A top-of-pipe timestamp waiting for the next stream to carry it as its
    * start timestamp. pending_start_ts_unordered marks a leading stamp on a
    * chip whose start stamps latch before barriers resolve (G17P, M5):
    * queue submission keeps it on the command's start when nothing precedes
    * it, and otherwise moves it to an ordered end-stamp carrier. */
   struct agx_timestamp_req pending_start_ts;
   bool pending_start_ts_unordered;

   /* On chips whose start stamps latch before barriers resolve: a
    * timestamp recorded before any stream of the command buffer, waiting for
    * a first render stream to carry it on its vertex end stamp (vtx_end),
    * which is latched after the render's barriers and remains distinct from
    * fragment end (end). That render waits for lead_scope, the kinds of the
    * stamp's first scope as hk_sync_src_dep() takes them: the resets of
    * timestamp queries alone for a top-of-pipe stamp, whose first scope is
    * empty; the earlier work of its stages and the earlier timestamps for
    * any other. A compute stream has no separate start-side end stamp, so
    * opening one first flushes lead_ts into a preceding timestamp-only
    * carrier (hk_sync_flush_lead_timestamp()). */
   struct agx_timestamp_req lead_ts;
   uint16_t lead_scope;
   /* A first render stream that took a graphics-scoped leading timestamp
    * (lead_scope & HK_SYNC_GFX): its vertex-half wait is deferred until the
    * render closes (hk_sync_resolve_lead_ts()), when a heavy geometry render
    * detaches lead_ts onto a preceding timestamp-only compute carrier so TA
    * can overlap earlier fragment work while FRAG remains ordered after it. */
   struct hk_cs *lead_ts_vdm;
   struct hk_sync_dep lead_ts_dep[HK_SYNC_NUM_SQ];
   bool has_unordered_start_ts;
   bool has_gpu_query_reset;

   /* Recording the commands of an acceleration-structure build
    * (hk_sync_barrier()). */
   bool as_build;
   /* The compute stream the latest acceleration-structure build ended in,
    * and its launch count then (hk_sync_note_as_build_end()). */
   struct hk_cs *as_build_end_cs;
   uint32_t as_build_end_cmds;

   /* Timestamps written as copies of an earlier end stamp
    * (hk_sync_write_timestamp()), and the latest stream on each subqueue
    * whose stamp they read. Entries live in stamp_copies[] at the tail,
    * bounded by stamp_copy_count. */
   uint8_t stamp_copy_count;
   /* A later timestamp was placed on a stream without flushing the pending
    * copies first (for example inside a render pass, or on a pass-merge
    * candidate). Converting those pending copies into post-stream carriers
    * could then latch them after that later timestamp, so they must stay
    * value copies of their sources. */
   bool stamp_copy_must_copy;
   /* True if any control stream in this command buffer carries host-published
    * end-timestamp aliases (hk_cs::timestamp.end_aliases_inline /
    * timestamp_end_aliases). Fast guard for reset/copy/event hazard checks. */
   bool has_end_aliases;
   struct hk_cs *stamp_copy_after[HK_SYNC_NUM_SQ];

   /* Source kinds of the host-availability dependencies recorded and not yet
    * flushed (hk_sync_defer_host_flush()). Submission flushes them once,
    * after this submission's work (hk_sync_host_flush_prefix()). */
   uint16_t host_flush_kinds;

   /* Tile hazards: attachment footprints of the open pass instance (stored in
    * pass_fp[] at the tail, bounded by pass_fp_count) and the latest earlier
    * render stream it shares a tile with. The command buffer keeps the
    * recorded instances (hk_cmd_buffer::sync_pass_records). */
   uint8_t pass_fp_count;
   bool pass_fp_exact;
   struct hk_cs *pass_tile_wait[HK_SYNC_NUM_SQ];
   /* The latest earlier render or compute fill per subqueue that only the
    * fragment half waits for: it shares only whole tiles with the instance
    * (hk_sync_queue::load_hazard_frag for VDM,
    * hk_sync_queue::load_hazard_frag_cdm for CDM). */
   struct hk_cs *pass_tile_wait_frag[HK_SYNC_NUM_SQ];
   /* Latest earlier VDM render whose attachment overlaps this pass instance
    * across a deferred COLOR_ATTACHMENT_OUTPUT -> COLOR_ATTACHMENT_OUTPUT
    * memory barrier. */
   struct hk_cs *pass_att_wait;
   /* Latest CDM stream (pre_gfx / post_gfx) left behind when an empty mid-pass
    * render is dropped without fills. Applied to both halves of subsequent
    * renders in the pass without clobbering pass_tile_first / pass_tile_last. */
   struct hk_cs *pass_pre_gfx_wait;
   struct hk_cs *suspended_pre_gfx_wait;
   /* Latest intra-CB VDM render covered only by attachment-only memory or
    * image barriers (COLOR_ATTACHMENT_OUTPUT / EARLY_FRAGMENT_TESTS /
    * LATE_FRAGMENT_TESTS), resolved against exact attachment overlap on later
    * renders and folded into req[HK_SYNC_GFX_FRAG][VDM] on non-attachment
    * barriers, timestamps, events, and command buffer end. */
   struct hk_cs *att_barrier_vdm;
   /* The latest stream that a narrowed image barrier left out of a graphics
    * requirement. An image barrier limits its memory dependency to the
    * image, but its execution dependency covers all work in its source
    * stages. The renders and copies it leaves out cannot have written the
    * image, but they may still read what later work overwrites. Compute and
    * transfer destinations wait for all of them; graphics work waits for
    * those it may overwrite (barrier_skip_wait()). Folded into
    * req[HK_SYNC_GFX_FRAG] at the end of the command buffer. */
   struct hk_cs *barrier_skip[HK_SYNC_NUM_SQ];
   /* Bounded deferred table for non-aliasing attachment -> shader-read
    * (FRAGMENT_SHADER, optionally also pre-rasterization HK_SYNC_GFX_IMG)
    * image barriers. Entries stay deferred until a draw's read_img_bloom or
    * vertex image bloom matches (hk_sync_frag_images() /
    * hk_sync_vertex_images*()), a meta/out-of-pass render runs, the table
    * overflows, or hk_sync_fold_att_barrier() folds them. att_barrier_vdm
    * always dominates frag_img_barrier_max_vdm and
    * frag_img_barrier_vtx_max_vdm. */
   uint8_t frag_img_barrier_count;
   uint64_t frag_img_barrier_bloom;
   struct hk_cs *frag_img_barrier_max_vdm;
   struct hk_cs *frag_img_barrier_vtx_max_vdm;
   /* Monotonic generation incremented whenever frag_img_barriers[] or
    * cdm_ro_img_barriers[] changes, for O(1) draw-time memoization. */
   uint32_t def_img_barrier_gen;
   /* Bounded deferred table for compute -> graphics read-only image barriers
    * (both explicit COMPUTE -> FRAG/PRE_RASTER shader-read image barriers and
    * compute-write -> read-only layout transitions whose dstStageMask omits
    * graphics stages). Entries stay deferred until a draw's read_img_bloom or
    * vertex image bloom matches (hk_sync_frag_images() /
    * hk_sync_vertex_images*()), a render conflicts on attachments or writes
    * external memory, a meta/out-of-pass render or query runs, a later barrier
    * covers their pending stages or chains through them, the table overflows,
    * or hk_sync_fold_cdm_ro_img_barriers() folds them at command-buffer end. */
   uint8_t cdm_ro_img_barrier_count;
   uint8_t cdm_ro_img_barrier_frag_count;
   uint8_t cdm_ro_img_barrier_vtx_count;
   uint8_t cdm_ro_img_barrier_exec_count;
   uint8_t cdm_ro_img_barrier_frag_exec_count;
   uint16_t cdm_ro_img_barrier_prior;
   uint16_t cdm_ro_img_barrier_frag_prior;
   uint16_t cdm_ro_img_barrier_vtx_prior;
   uint16_t cdm_ro_img_barrier_exec_prior;
   uint16_t cdm_ro_img_barrier_frag_exec_prior;
   uint64_t cdm_ro_img_barrier_bloom;
   uint64_t cdm_ro_img_barrier_frag_bloom;
   uint64_t cdm_ro_img_barrier_vtx_bloom;
   struct hk_cs *cdm_ro_img_barrier_max_cdm;
   struct hk_cs *cdm_ro_img_barrier_frag_max_cdm;
   struct hk_cs *cdm_ro_img_barrier_vtx_max_cdm;
   struct hk_cs *cdm_ro_img_barrier_exec_max_cdm;
   struct hk_cs *cdm_ro_img_barrier_frag_exec_max_cdm;
   /* Bloom of images with an in-CB layout transition while compute work was
    * pending, plus the latest CDM stream present when recorded, so deferred
    * COMPUTE -> graphics read-only image barriers still check WAR against
    * attachment-optimal renders after an intervening layout transition. */
   uint64_t cdm_att_transition_bloom;
   struct hk_cs *cdm_att_transition_cdm;
   /* Bloom of images transitioned via a VkImageMemoryBarrier2 whose own
    * stages did not force an unnarrowed GFX -> GFX_FRAG VDM wait (e.g.,
    * srcStageMask = NONE or attachment-only paired with a color-attachment
    * memory barrier), so narrowed attachment barriers still check WAR
    * against read_img_bloom for those images even in attachment-optimal
    * layouts. Also of images a render pass transitions as it begins, with no
    * image barrier (hk_sync_pass_transition()). */
   uint64_t att_transition_bloom;
   /* Latest VDM stream present when att_transition_bloom was last populated.
    * Layout transitions only order WAR against renders at or before this
    * watermark (rec->last->sync.seq <= att_transition_vdm->sync.seq); renders
    * recorded after the transition cannot be ordered before it. */
   struct hk_cs *att_transition_vdm;
   /* Watermark of the latest graphics VDM stream whose writes or footprints
    * are not att_exact (HK_SYNC_GFX_MEM, inexact footprint, out-of-pass VDM,
    * in-pass query, or folded resolve), for O(1) must_vdm resolution. */
   struct hk_cs *last_non_exact_gfx_vdm;
   /* Latest intra-CB VDM render that executed a render-start USC cache
    * invalidate with no intervening compute stream, HK_SYNC_GFX_MEM write,
    * host-source barrier, or event since. */
   struct hk_cs *usc_inval_vdm;
   /* True if any VDM render in this command buffer elided its render-start
    * USC cache invalidate. */
   bool has_usc_inval_elided;
   /* Attachment producers, including a compute replacement of a clear. */
   struct hk_cs *pass_tile_first, *pass_tile_last;
   /* The last attachment producer of a suspended pass instance, which the
    * resuming instance continues from. */
   struct hk_cs *suspended_last;

   /* Layout transitions the driver performs as work (brl_sync_transition_*):
    * the requirement of the transition being recorded, whether its streams
    * are being recorded, next_seq when they started, and the latest stream
    * of any such transition on each subqueue. brl_transition_carry is
    * hk_sync_stream::brl_carry for its streams. */
   struct hk_sync_dep brl_transition_dep[HK_SYNC_NUM_SQ];
   uint16_t brl_transition_carry;
   bool brl_transition_active;
   uint32_t brl_transition_seq;
   struct hk_cs *brl_transition_last[HK_SYNC_NUM_SQ];

   /* Per-slot geometry heap tracking (1..HK_HEAP_SLOTS, 0 = none). */
   uint8_t pass_heap_slot;
   struct hk_cs *pass_heap_last[HK_SYNC_NUM_SQ];
   struct hk_cs *last_heap_slot[HK_HEAP_SLOTS][HK_SYNC_NUM_SQ];

   /* Snapshot of hk_device::buffer_alias_mem_gen taken before the first
    * alias-image-only render in this command buffer was exempted from
    * HK_SYNC_GFX_MEM. */
   bool has_alias_image_render;
   uint32_t buffer_alias_mem_gen;

   /* Snapshot of hk_device::image_va_alias_gen taken before the first
    * non-overlapping ALIAS_BIT image got an exact att_bloom / vtx_img_bloom
    * in this command buffer. If image_va_alias_gen advances before submit,
    * submit-time resolution degrades all bloom narrowing in this CB to
    * UINT64_MAX. */
   bool used_alias_att_bloom;
   uint64_t alias_att_bloom_gen;
   uint64_t alias_buf_img_gen;

   /* True when a VkBufferMemoryBarrier2 in this command buffer omitted
    * HK_SYNC_GFX_IMG because no linear image aliased a VkBuffer at record
    * time. Checked at submit against dev->live_linear_image_buffer_aliases so
    * post-record linear-image alias creation fails closed for vtx_images
    * renders both within and across command buffers. */
   bool buf_barrier_skipped_gfx_img;

   /* Bounded deferred VA-range table for VkBufferMemoryBarrier2 entries
    * targeting vertex/index input and/or indirect/conditional-render reads.
    * Entries live in def_buf_barriers[] at the tail. */
   uint8_t def_buf_barrier_count;
   uint32_t def_buf_barrier_vb_mask;
   uint32_t def_buf_barrier_ind_mask;
   uint32_t def_buf_barrier_gen;

   /* Count-guarded tail arrays skipped by hk_sync_reset(): every entry is
    * overwritten via a full struct assignment before its count advances, and
    * every reader stays below *_count. */
   struct hk_stamp_copy stamp_copies[HK_SYNC_STAMP_COPIES];
   struct hk_sync_footprint pass_fp[HK_SYNC_MAX_PASS_FOOTPRINTS];
   struct hk_sync_xfer_write xfer_writes[HK_SYNC_XFER_WRITES];
   struct hk_sync_frag_img_barrier frag_img_barriers[HK_SYNC_FRAG_IMG_BARRIERS];
   struct hk_sync_cdm_ro_img_barrier
      cdm_ro_img_barriers[HK_SYNC_CDM_RO_IMG_BARRIERS];
   struct hk_sync_def_buf_barrier
      def_buf_barriers[HK_SYNC_MAX_DEF_BUF_BARRIERS];
};

#define HK_SYNC_RETIRED_RING 64

struct hk_sync_retired {
   uint64_t point;
   uint64_t ord[HK_SYNC_NUM_SQ];
};

/* A compute prefix through a packet completes at least 'covers' renders.
 * These are final physical ordinals, never pre-pack indices or pointers.
 * Losing an entry can only cost an optimization. */
#define HK_SYNC_DAG_HISTORY 8
struct hk_sync_dag_proof {
   uint64_t through, covers;
};
struct hk_sync_dag_reduction {
   struct hk_sync_dag_proof prefix[HK_SYNC_DAG_HISTORY];
   unsigned newest;
};

struct hk_sync_queue_undo;

/* Per-queue state: kinds of streams ever submitted on each subqueue. A
 * dependency on earlier submits of a kind that never ran is no dependency.
 *
 * All scalar fields precede `undo` so submission rollback snapshots only the
 * compact scalar prefix and logs individual writes to the three tail ring
 * buffers instead of copying the entire ~19 KiB struct on every submit. */
struct hk_sync_queue {
   uint16_t ever[HK_SYNC_NUM_SQ];
   uint8_t heap_slot_ever[HK_SYNC_NUM_SQ];
   bool exact_prior;
   /* G13/G14 retain upstream's order after both preceding engine prefixes. */
   bool serialize;
   /* Serialized queue that still records dependencies so a render whose
    * vertex half depends on no earlier render can order only its fragment
    * half after the serialized prefix. */
   bool stage_overlap;
   /* Union of image-barrier blooms carried by tail[HK_SYNC_GFX_IMG][CDM];
    * cleared when that tail retires. */
   uint64_t tail_cdm_img_bloom;
   bool recent_non_monotonic;
   /* Complete writes need no preservation query against other complete
    * writes, including entries evicted from the bounded ring: only a
    * preserving footprint shares a tile (footprints_share_tile()). Retain
    * all writes for a future partial-tile or sparse-layer pass. Always set
    * by hk_queue_create(); tests clear it to cover the conservative path.
    */
   bool precise_tile_evictions;
   /* A single command buffer already owns the complete footprint list. */
   bool direct_single_footprints;
   /* The kernel runs a render's fragment work after the previous render's on
    * this queue, partial renders included, so a render that only loads whole
    * tiles an earlier render stores waits for it in its fragment half alone
    * (hk_sync.h, tile hazards). */
   bool load_hazard_frag;
   /* The kernel additionally guarantees partial renders stay ordered behind
    * frag_prior_compute (DRM_AURORA_FEAT_ORDERED_PARTIAL_RENDERS), so a
    * whole-tile render after a whole-tile compute fill waits in its fragment
    * half alone. */
   bool load_hazard_frag_cdm;
   /* Tiling that names any render waits for the previous render of the queue
    * (agx_aurora_v2_tiling_waits_previous()). */
   bool ta_waits_previous;
   /* Kernel accepts prior_vdm_ta on compute commands
    * (DRM_ASAHI_FEATURE_COMPUTE_TA_BARRIERS) and exact priors are active. */
   bool compute_ta_barriers;

   uint32_t recent_next, recent_count;
   uint32_t recent_vdm_att_next, recent_vdm_att_count;
   uint32_t recent_cdm_next, recent_cdm_count;
   uint32_t retired_next, retired_count;

   uint64_t submitted[HK_SYNC_NUM_SQ];
   /* Exact priors: highest CDM ordinal on this queue already covered by a
    * memory-scoped deferred host flush (used to elide redundant host flushes
    * when host_qcopy strips the sole CDM stream of a render-only submit). */
   uint64_t host_flushed_cdm;
   /* Exact priors: every command of the submission being resolved waits
    * through these ordinals (same-queue semaphore waits, hk_gpu_waits.h).
    * Set by the submitter around hk_sync_resolve_submit_ex() and
    * hk_sync_host_flush_prefix(), zero otherwise. */
   uint64_t wait_floor[HK_SYNC_NUM_SQ];
   /* Exact priors: highest still-unretired producer ordinals lowered from a
    * same-queue semaphore wait (hk_sync_apply_wait_tails()). Retained until
    * retirement so layout-transition streams (brl_transition) whose own
    * brl_carry only tracks source-stage chains remain ordered across
    * subsequent submissions, without stalling unrelated commands. */
   uint64_t sem_wait_floor[HK_SYNC_NUM_SQ];
   uint64_t last_absolute[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];
   uint64_t tail[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];
   uint64_t tail_vtx_indirect[HK_SYNC_NUM_SQ];
   uint64_t tail_cdm_vdm_ta;
   uint64_t tail_buf_mem_linear_img[HK_SYNC_NUM_SQ];
   uint64_t last_heap_slot[HK_HEAP_SLOTS][HK_SYNC_NUM_SQ];
   /* G17P: the largest render ordinal known to have finished before the tiling
    * kick of render `ta_cover_at` starts (hk_drm_g17p_tiling_ordered()). */
   uint64_t ta_cover;
   uint64_t ta_cover_at;
   /* G17P, with ta_waits_previous: the ordinal of the latest render whose
    * tiling named a render (hk_drm_g17p_tiling_waited()). */
   uint64_t ta_waited;
   /* G17P: largest render ordinal waited on by a primary-queue compute command
    * and the earliest queue-local compute ordinal that waited on it
    * (hk_drm_g17p_tiling_cdm_covered()). */
   uint64_t ta_cdm_cover;
   uint64_t ta_cdm_cover_at;
   uint64_t recent_max, evicted;
   /* The latest points of dropped render-subqueue and compute-subqueue
    * footprints, and of dropped partial-tile ones among each
    * (recent_conflict()). evicted is the largest of evicted_vdm and
    * evicted_cdm. */
   uint64_t evicted_vdm, evicted_vdm_partial, evicted_cdm, evicted_cdm_partial;
   uint64_t recent_last_point;
   uint64_t last_preserve, evicted_preserve;
   uint64_t recent_vdm_att_evicted;
   uint64_t recent_cdm_evicted;
   uint64_t retired_ord[HK_SYNC_NUM_SQ];
   uint64_t retired_checked_completed;

   /* Part of the scalar rollback snapshot, including failed kick retries. */
   struct hk_sync_dag_reduction reduction;

   /* Active per-submit undo log while hk_sync_resolve_submit_ex() mutates
    * the tail rings below; NULL at all other times. */
   struct hk_sync_queue_undo *undo;

   /* Tile hazards across submissions: a ring of the footprints recently
    * submitted on this queue. An entry is live until the queue timeline
    * reaches its point. `evicted` is the latest point of an entry the ring
    * dropped, which keeps the check conservative while that point is live. */
   struct hk_sync_recent recent[HK_SYNC_RECENT_FOOTPRINTS];
   /* Recent VDM renders' attachment blooms for exact-image HK_SYNC_GFX_IMG
    * narrowing across submissions. */
   struct hk_sync_vdm_att recent_vdm_att[HK_SYNC_RECENT_VDM_ATT];
   /* Recent CDM streams' write-class metadata for exact pure-image CDM TA
    * narrowing across submissions. */
   struct hk_sync_cdm_rec recent_cdm[HK_SYNC_RECENT_CDM];
   /* Retired-ordinal map for exact priors: each entry pairs a queue timeline
    * point with the submitted VDM/CDM ordinals through that submission. Once
    * `completed >= point`, every ordinal up to `ord[sq]` has retired and can
    * be pruned to 0. */
   struct hk_sync_retired retired[HK_SYNC_RETIRED_RING];
};

static_assert(
   offsetof(struct hk_sync_queue, undo) +
         sizeof(((struct hk_sync_queue *)0)->undo) ==
      offsetof(struct hk_sync_queue, recent) &&
   offsetof(struct hk_sync_queue, recent) +
         sizeof(((struct hk_sync_queue *)0)->recent) ==
      offsetof(struct hk_sync_queue, recent_vdm_att) &&
   offsetof(struct hk_sync_queue, recent_vdm_att) +
         sizeof(((struct hk_sync_queue *)0)->recent_vdm_att) ==
      offsetof(struct hk_sync_queue, recent_cdm) &&
   offsetof(struct hk_sync_queue, recent_cdm) +
         sizeof(((struct hk_sync_queue *)0)->recent_cdm) ==
      offsetof(struct hk_sync_queue, retired) &&
   offsetof(struct hk_sync_queue, retired) +
         sizeof(((struct hk_sync_queue *)0)->retired) ==
      sizeof(struct hk_sync_queue),
   "hk_sync_queue tail must contain only the logged ring buffers");

#define HK_SYNC_UNDO_RECENT_INLINE 32
#define HK_SYNC_UNDO_VDM_ATT_INLINE 32
#define HK_SYNC_UNDO_CDM_INLINE 32
#define HK_SYNC_UNDO_RETIRED_INLINE 4

struct hk_sync_undo_recent {
   uint16_t idx;
   struct hk_sync_recent val;
};

struct hk_sync_undo_vdm_att {
   uint8_t idx;
   struct hk_sync_vdm_att val;
};

struct hk_sync_undo_cdm {
   uint8_t idx;
   struct hk_sync_cdm_rec val;
};

struct hk_sync_undo_retired {
   uint8_t idx;
   struct hk_sync_retired val;
};

/* Per-queue rollback record for submissions the kernel may refuse without
 * touching outputs (DRM_ASAHI_FEATURE_SUBMIT_REFUSAL_UNTOUCHED). Common
 * submissions snapshot only the scalar prefix and log the few ring slots
 * mutated during hk_sync_resolve_submit_ex(); giant submissions lazily
 * reconstruct a full-ring backup in the embedded fallback buffers without
 * allocating. */
struct hk_sync_queue_undo {
   /* Rounded up to whole uint64_t slots so ABIs where alignof(uint64_t) == 4
    * (e.g. 32-bit x86 FEX guest builds) still cover the entire scalar prefix
    * when offsetof(struct hk_sync_queue, undo) is 4 mod 8. */
   uint64_t scalars[(offsetof(struct hk_sync_queue, undo) +
                     sizeof(uint64_t) - 1) /
                    sizeof(uint64_t)];

   uint8_t recent_count;
   uint8_t vdm_att_count;
   uint8_t cdm_count;
   uint8_t retired_count;
   bool recent_full_saved;
   bool vdm_att_full_saved;
   bool cdm_full_saved;
   bool retired_full_saved;

   struct hk_sync_undo_recent recent_saved[HK_SYNC_UNDO_RECENT_INLINE];
   struct hk_sync_undo_vdm_att vdm_att_saved[HK_SYNC_UNDO_VDM_ATT_INLINE];
   struct hk_sync_undo_cdm cdm_saved[HK_SYNC_UNDO_CDM_INLINE];
   struct hk_sync_undo_retired retired_saved[HK_SYNC_UNDO_RETIRED_INLINE];

   struct hk_sync_recent recent_full[HK_SYNC_RECENT_FOOTPRINTS];
   struct hk_sync_vdm_att vdm_att_full[HK_SYNC_RECENT_VDM_ATT];
   struct hk_sync_cdm_rec cdm_full[HK_SYNC_RECENT_CDM];
   struct hk_sync_retired retired_full[HK_SYNC_RETIRED_RING];
};

static_assert(sizeof(((struct hk_sync_queue_undo *)0)->scalars) >=
                 offsetof(struct hk_sync_queue, undo),
              "hk_sync_queue_undo scalar buffer must cover the scalar prefix");

static inline void
hk_sync_queue_undo_begin(struct hk_sync_queue *q, struct hk_sync_queue_undo *u)
{
   assert(!q->undo);
   memcpy(u->scalars, q, offsetof(struct hk_sync_queue, undo));
   u->recent_count = 0;
   u->vdm_att_count = 0;
   u->cdm_count = 0;
   u->retired_count = 0;
   u->recent_full_saved = false;
   u->vdm_att_full_saved = false;
   u->cdm_full_saved = false;
   u->retired_full_saved = false;
   q->undo = u;
}

static inline void
hk_sync_queue_undo_end(struct hk_sync_queue *q)
{
   q->undo = NULL;
}

void hk_sync_queue_undo_rollback(struct hk_sync_queue *q,
                                 const struct hk_sync_queue_undo *u);

void hk_sync_reset(struct hk_cmd_buffer *cmd);

/* Stage masks to stream kinds, for a first synchronization scope. */
uint16_t hk_sync_kinds_src(VkPipelineStageFlags2 stages);
/* And for a second synchronization scope. */
uint16_t hk_sync_kinds_dst(VkPipelineStageFlags2 stages);

/* Whether a first scope with these stages includes DRAW_INDIRECT as the stage
 * that dispatches and ray tracing start with, and so continues a chain through
 * HK_SYNC_CHAIN_COMPUTE. Graphics stages do not count: a first scope that names
 * them takes over what graphics work waits for (hk_sync_chain_kinds()). */
bool hk_sync_src_after_indirect(VkPipelineStageFlags2 stages);

/* Adds the scopes of one image barrier to src and dst, as
 * hk_sync_dependency_kinds() counts them. */
void brl_sync_image_barrier_kinds(const VkImageMemoryBarrier2 *barrier,
                                  bool image_class, uint16_t *src,
                                  uint16_t *dst);

/*
 * Layout transitions the driver performs as work. Vulkan orders an image
 * layout transition after the first synchronization scope of its barrier and
 * before the second (Vulkan 1.4, 7.7.4 "Image Layout Transitions"), and in
 * submission order with every other layout transition on the queue. A
 * transition the driver records as streams (brl_discard_init_record()) follows
 * exactly that:
 *
 *    brl_sync_transition_kinds()   for each image barrier it performs
 *    brl_sync_transition_prepare() before the dependency's hk_sync_barrier(),
 *                                  so other barriers of the dependency do not
 *                                  widen the first scope
 *    brl_sync_transition_chain()   then, if brl_sync_transition_kinds() is true
 *                                  for one of them
 *    brl_sync_transition_begin()   streams created from here on wait on that
 *                                  requirement alone, not on what the recorded
 *                                  dependencies ask of transfer-class work,
 *                                  in this command buffer or, at submission,
 *                                  in earlier ones (hk_sync_stream::brl_carry)
 *    brl_sync_transition_end()     later work of the second scope waits on the
 *                                  transition's streams, nothing else does
 *
 * The streams are of the transfer class, so a later first scope naming the
 * transfer stages also covers them.
 */

/* Adds the scopes one image barrier gives the transition it performs. A queue
 * family acquire ignores its source stages unless the dependency has
 * VK_DEPENDENCY_QUEUE_FAMILY_OWNERSHIP_TRANSFER_USE_ALL_STAGES_BIT_KHR: the
 * release and the semaphore between them order it. An automatic layout
 * transition of a render pass (render_pass: the common runtime's
 * runtime_rp_barrier) is ordered by the subpass dependencies, which arrive as
 * the dependency's memory barriers while the image barrier names no source
 * stage; their scopes are added too.
 *
 * dst also gets the chain classes (hk_sync_chain_classes()). It may be the
 * union of several barriers, and hk_sync_second_scope() only completes a scope
 * that names none of them.
 *
 * Returns whether the first scope added continues a chain through
 * HK_SYNC_CHAIN_COMPUTE (hk_sync_src_after_indirect()). */
bool brl_sync_transition_kinds(const VkDependencyInfo *info,
                               const VkImageMemoryBarrier2 *barrier,
                               bool image_class, bool acquire, bool render_pass,
                               uint16_t *src, uint16_t *dst);

void brl_sync_transition_prepare(struct hk_cmd_buffer *cmd, uint16_t src_kinds);
void brl_sync_transition_chain(struct hk_cmd_buffer *cmd);
void brl_sync_transition_begin(struct hk_cmd_buffer *cmd);
void brl_sync_transition_end(struct hk_cmd_buffer *cmd, uint16_t dst_kinds);

/* Union of the scopes of every barrier in a dependency. With image_class,
 * an image barrier whose second scope names graphics work names
 * HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG instead of HK_SYNC_GFX. */
void hk_sync_dependency_kinds(const VkDependencyInfo *info, bool image_class,
                              uint16_t *src, uint16_t *dst);

/* The stages a dependency chain can continue from in a first scope, and those
 * it reaches in a second one: HK_SYNC_CHAIN_INPUT, HK_SYNC_CHAIN_GEOM and
 * HK_SYNC_GFX_FRAG for the graphics stages in the order they run,
 * HK_SYNC_CHAIN_COMPUTE and HK_SYNC_XFER. A first scope takes in the stages
 * before the ones it names and a second scope the stages after them. Two
 * barriers form a chain if hk_sync_chain_dst() of the first and
 * hk_sync_chain_src() of the second have a stage in common. Builds of
 * acceleration structures count as the compute shader here. */
uint16_t hk_sync_chain_src(VkPipelineStageFlags2 stages);
uint16_t hk_sync_chain_dst(VkPipelineStageFlags2 stages);

/* The chain classes a second scope raises besides its kinds
 * (hk_sync_kinds_dst()). HK_SYNC_COMPUTE stands for HK_SYNC_CHAIN_COMPUTE. */
uint16_t hk_sync_chain_classes(VkPipelineStageFlags2 stages);

/* The destination classes and chain classes that a lowered same-queue
 * semaphore wait with the given destination stage mask raises in
 * hk_sync_queue::tail. An unspecified mask (0) fails closed to all GPU
 * destination and chain classes. */
uint16_t hk_sync_wait_dst_kinds(VkPipelineStageFlags2 stages);

/* Add the chains of all barriers of a dependency to the scopes that
 * hk_sync_dependency_kinds() returned, for hk_sync_barrier(). */
void hk_sync_dependency_chains(const VkDependencyInfo *info, uint16_t *src,
                               uint16_t *dst);

/* Whether a barrier's second scope performs a device-to-host memory domain
 * operation: names a host access, or MEMORY_READ or MEMORY_WRITE with the
 * host stage in its destination scope. ALL_COMMANDS does not include the host
 * stage. A host write needs the earlier device writes written back first as
 * much as a host read does: a line written back after it would overwrite it. */
static inline bool
hk_sync_barrier_has_host_access(VkPipelineStageFlags2 dst_stages,
                                VkAccessFlags2 dst_access)
{
   if (dst_access & (VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT))
      return true;

   return (dst_stages & VK_PIPELINE_STAGE_2_HOST_BIT) &&
          (dst_access &
           (VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT));
}

/* Whether a dependency performs a device-to-host memory domain operation: a
 * barrier names a host access, or MEMORY_READ or MEMORY_WRITE with the host
 * stage in its destination scope. */
bool hk_sync_dependency_has_host_access(const VkDependencyInfo *info);

/* Whether a memory or buffer barrier of the dependency makes memory visible to
 * compute work that may read it other than through shader loads, such as
 * descriptor buffers. The ordering record of a launch does not stand in for the
 * strong flush there. */
bool hk_sync_dependency_has_cdm_fetch(const VkDependencyInfo *info);

/* Whether a memory or buffer barrier of the dependency continues the chain of
 * cs, an open compute stream (hk_cs::pending_gfx_chain), to compute work that
 * may read memory other than through shader loads, such as descriptor buffers.
 * Ask before hk_sync_note_gfx_chain() for the same dependency. */
bool hk_sync_dependency_chains_cdm_fetch(const struct hk_cs *cs,
                                         const VkDependencyInfo *info);

/* Whether any barrier (memory, buffer, or image) of the dependency continues a
 * deferred compute -> graphics-only chain (hk_cs::pending_gfx_visibility_flush
 * + hk_cs::pending_gfx_chain) back to compute, transfer, or host work. When
 * non-NULL, *chains_host is set if any chaining barrier reaches host. Ask
 * before hk_sync_note_gfx_chain() for the same dependency. */
bool hk_sync_dependency_chains_cdm(const struct hk_cs *cs,
                                   const VkDependencyInfo *info,
                                   bool *chains_host);

/* Record the graphics stages that the dependency makes wait for writes which
 * cs, an open compute stream or NULL, has yet to flush. */
void hk_sync_note_gfx_chain(struct hk_cs *cs, const VkDependencyInfo *info);

/* The first synchronization scopes, as kinds, of the barriers of a dependency
 * that perform a device-to-host domain operation. Zero when none does, or
 * when their first scopes hold no device work. */
uint16_t hk_sync_host_flush_kinds(const VkDependencyInfo *info);

/* Defer the host availability a dependency asks for to the submission:
 * nothing is recorded, so a barrier-only command buffer stays without
 * streams. */
void hk_sync_defer_host_flush(struct hk_cmd_buffer *cmd,
                              const VkDependencyInfo *info);

/* The host availability a pipeline barrier asks for: the open compute stream
 * to record the memory-scoped flush in, when that stream holds work and
 * already follows the dependency's first scope (it then also waits for what
 * that scope names), or NULL, with the flush deferred to the submission
 * (hk_sync_defer_host_flush()) or none needed. */
struct hk_cs *hk_sync_host_flush(struct hk_cmd_buffer *cmd,
                                 const VkDependencyInfo *info);

/* Take the deferred host-availability kinds, for an operation the host can
 * observe before the submission completes (an event write). */
uint16_t hk_sync_take_host_flush(struct hk_cmd_buffer *cmd);

/* Record an execution dependency: all earlier streams of the source kinds
 * complete before any later stream of the destination kinds starts. Kinds
 * without the stages of hk_sync_chain_src() and hk_sync_chain_dst() chain as
 * any stage of that work. */
void hk_sync_barrier(struct hk_cmd_buffer *cmd, uint16_t src_kinds,
                     uint16_t dst_kinds);

/* The same for the union of an application dependency's scopes
 * (hk_sync_dependency_kinds(), hk_sync_dependency_chains()). Only the second
 * scopes of barriers that continue a chain through HK_SYNC_CHAIN_COMPUTE take
 * it over. hk_sync_pipeline_barrier_info() records each barrier's scopes
 * instead of their union. */
void hk_sync_dependency_barrier(struct hk_cmd_buffer *cmd,
                                const VkDependencyInfo *info, bool image_class);
void hk_sync_note_buffer_bind(struct hk_device *dev,
                              struct hk_device_memory *mem,
                              VkBufferUsageFlags2 usage);
void hk_sync_note_buffer_va_bind(struct hk_device *dev,
                                 struct hk_buffer *buffer,
                                 struct hk_device_memory *mem,
                                 uint64_t offset);
void hk_sync_note_buffer_destroy(struct hk_device *dev,
                                 struct hk_buffer *buffer);
void hk_sync_note_memory_va_alias_all_ex(struct hk_device *dev,
                                         struct hk_device_memory *mem,
                                         bool poison_buf);
void hk_sync_note_memory_va_alias_all(struct hk_device *dev,
                                      struct hk_device_memory *mem);
void hk_sync_note_image_bind(struct hk_device *dev, struct hk_image *image,
                             struct hk_device_memory *mem);
void hk_sync_note_image_destroy(struct hk_device *dev, struct hk_image *image);
void hk_sync_note_memory_free(struct hk_device *dev,
                              struct hk_device_memory *mem);
bool hk_image_attachment_reaches_memory(const struct hk_image *image,
                                        bool *alias_image_out);
uint64_t hk_image_att_bloom(const struct vk_image *image);
uint64_t hk_image_att_bloom_cmd(struct hk_cmd_buffer *cmd,
                                const struct vk_image *image);
void hk_sync_note_alias_att_bloom(struct hk_cmd_buffer *cmd,
                                  uint64_t alias_gen);
void hk_sync_note_alias_att_bloom_ex(struct hk_cmd_buffer *cmd,
                                     uint64_t alias_gen,
                                     uint64_t buf_img_gen);
void hk_sync_pipeline_barrier_info(struct hk_cmd_buffer *cmd,
                                   const VkDependencyInfo *info,
                                   bool image_class);
void hk_sync_pass_pipeline_barrier(struct hk_cmd_buffer *cmd,
                                   const VkDependencyInfo *info,
                                   bool image_class);
void hk_sync_pass_barrier(struct hk_cmd_buffer *cmd, uint16_t src_kinds,
                          uint16_t dst_kinds);

/* The requirement that "all earlier streams of these kinds complete", for
 * the stream self when it is one the requirement will be applied to (it is
 * then every stream before self), or for a stream still to be created. */
void hk_sync_src_dep(struct hk_cmd_buffer *cmd, uint16_t src_kinds,
                     struct hk_cs *self, struct hk_sync_dep dep[HK_SYNC_NUM_SQ]);

/* A compute stream for a query command, ordered after earlier query work. */
struct hk_cs *hk_query_command_cs(struct hk_cmd_buffer *cmd);

/* The render stream draws with a pre-rasterization shader that reads images:
 * its vertex half joins the image-barrier requirements (HK_SYNC_GFX_IMG). */
void hk_sync_vertex_images(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_vertex_exec(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_vertex_images_bloom(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                 uint64_t bloom);
void hk_sync_vertex_images_bloom_dims(struct hk_cmd_buffer *cmd,
                                      struct hk_cs *cs, uint64_t bloom,
                                      uint8_t dims);
/* The render stream draws with a hardware vertex shader that reads images
 * through descriptors the driver cannot enumerate and writes no memory: like
 * hk_sync_vertex_images(), except that the vertex half skips earlier renders
 * whose written attachments cs binds in attachment-only layouts
 * (struct hk_sync_att_list) or whose attachment dimensions are disjoint from
 * the vertex shaders' image dimensions, and pre_gfx (which never runs hardware
 * VS draws) is not upgraded with HK_SYNC_GFX_IMG even when that proof is
 * unavailable. */
void hk_sync_vertex_images_readonly(struct hk_cmd_buffer *cmd,
                                    struct hk_cs *cs);
void hk_sync_vertex_images_readonly_dims(struct hk_cmd_buffer *cmd,
                                         struct hk_cs *cs, uint8_t dims);
void hk_sync_atts_from_info(const VkRenderingInfo *info, uint32_t layers,
                            struct hk_sync_att_list *written,
                            struct hk_sync_att_list *excl, bool *exact);
/* The render stream draws with a pre-rasterization stage that may read or
 * write external memory, read vertex/index buffers, or read UBOs: its vertex
 * half joins the corresponding HK_SYNC_GFX_VTX_* class. */
void hk_sync_vertex_mem(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_vertex_vb(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_vertex_vb_ranges(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                              bool indexed);
void hk_sync_vertex_ubo(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_vertex_indirect(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_vertex_indirect_range(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                   uint64_t addr, uint64_t size);
void hk_sync_note_memory_write(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_restore_usc_inval(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_invalidate_usc_anchor(struct hk_cmd_buffer *cmd);
bool hk_sync_post_gfx_precedes_src(struct hk_cmd_buffer *cmd,
                                   struct hk_cs *post_gfx, uint16_t scope);
void hk_sync_note_marker_stream(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                uint16_t src_kinds);
struct hk_cs *hk_sync_get_marker_cs(struct hk_cmd_buffer *cmd,
                                    uint16_t src_kinds);
void hk_sync_inherit_stream(struct hk_cmd_buffer *cmd, struct hk_cs *dst,
                            struct hk_cs *src);

/* Every later stream of the given kinds waits on cs. */
void hk_sync_after_stream(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                          uint16_t dst_kinds);

/* Make an already-created pre-graphics stream wait on all prior requirements
 * strictly before it (used when lazy storage decompression appends to an
 * existing pre_gfx stream). */
void hk_sync_pre_gfx_wait_all(struct hk_cmd_buffer *cmd, struct hk_cs *pre_gfx);

/* Make a pre-graphics stream that performs an unannounced in-place image write
 * (such as decompressing a spilled NONE/NONE or LOAD/NONE colour attachment)
 * wait on all earlier work in this command buffer and prior submissions, and
 * order all later work after it. */
void hk_sync_pre_gfx_unbarriered_write(struct hk_cmd_buffer *cmd,
                                       struct hk_cs *pre_gfx);

/* The pre-graphics stream of the open render overwrites shader programs that
 * earlier renders of this command buffer run: wait for those renders, and keep
 * the instruction cache invalidate at the start of the open one. */
void hk_sync_pre_gfx_overwrites_programs(struct hk_cmd_buffer *cmd,
                                         struct hk_cs *pre_gfx);

/* Hooks from the control-stream machinery. */
void hk_sync_stream_created(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                            struct hk_cs **slot, bool compute);
void hk_sync_check_cs(struct hk_cmd_buffer *cmd);

/* Stage class of work entering the open general compute stream. Keep this
 * equivalent to stream_kind() for &cmd->current_cs.cs. */
#define hk_sync_general_cs_kind(cmd)                                           \
   ((cmd)->sync.kind_override ? (cmd)->sync.kind_override                      \
    : ((cmd)->sync.xfer_depth || (cmd)->sync.brl_transition_active)            \
       ? HK_SYNC_XFER                                                          \
    : (cmd)->sync.indirect ? HK_SYNC_COMPUTE | HK_SYNC_GFX_INDIRECT            \
                           : HK_SYNC_COMPUTE)
void hk_sync_forget_stream(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_note_pass_pre_gfx_wait(struct hk_cmd_buffer *cmd,
                                    struct hk_cs *cs);
#define HK_SYNC_MAX_UAB_SETS 8

static inline bool
hk_sync_uab_set_list_add(struct hk_sync_uab_set_list *list,
                         const struct hk_descriptor_set *set,
                         uint64_t alloc_id)
{
   if (!list || !set || !alloc_id || list->overflowed) {
      if (list)
         list->overflowed = true;
      return false;
   }
   for (uint8_t i = 0; i < list->count; ++i) {
      if (list->entries[i].set == set) {
         if (list->entries[i].alloc_id == alloc_id)
            return true;
         list->overflowed = true;
         return false;
      }
   }
   if (list->count >= HK_SYNC_MAX_UAB_SETS) {
      list->overflowed = true;
      return false;
   }
   list->entries[list->count++] = (struct hk_sync_uab_set_entry){
      .set = set,
      .alloc_id = alloc_id,
   };
   return true;
}

static inline bool
hk_sync_uab_set_list_merge(struct hk_sync_uab_set_list *dst,
                           const struct hk_sync_uab_set_list *src)
{
   if (!dst || !src || dst->overflowed || src->overflowed) {
      if (dst)
         dst->overflowed = true;
      return false;
   }
   for (uint8_t i = 0; i < src->count; ++i) {
      if (!hk_sync_uab_set_list_add(dst, src->entries[i].set,
                                    src->entries[i].alloc_id))
         return false;
   }
   return true;
}

bool hk_sync_resolve_cs_access_img_bloom(
   uint64_t base_bloom, const struct hk_sync_uab_set_list *uab_sets,
   uint64_t *bloom_out);
bool hk_sync_cdm_uab_access_disjoint_from_plane_vas(
   const struct hk_cs *cs, const uint64_t *plane_vas, uint8_t plane_va_count,
   uint64_t plane_bloom, uint64_t resolved_access_bloom);

void hk_sync_merge(struct hk_cmd_buffer *cmd, struct hk_cs *into,
                   struct hk_cs *from);
void hk_sync_replace_tail_vdms(struct hk_cmd_buffer *cmd,
                               struct hk_cs *const *old_vdms,
                               unsigned old_count,
                               struct hk_cs *const *new_vdms,
                               unsigned new_count);
void hk_sync_replace_vdm_run(struct hk_cmd_buffer *cmd,
                             struct hk_cs *const *old_vdms, unsigned old_count,
                             struct hk_cs *const *new_vdms, unsigned new_count,
                             const struct hk_sync_state *saved_sync,
                             size_t saved_pass_records_size);
void hk_sync_hoist_vdm_before(struct hk_cmd_buffer *cmd, struct hk_cs *a,
                              struct hk_cs *const *hoisted, unsigned count,
                              struct hk_cs *c);
void hk_sync_hoist_cdm_before_vdm(struct hk_cmd_buffer *cmd,
                                  struct hk_cs *vdm_cs,
                                  struct hk_cs *cdm_cs);

/* M5: merging compute stream from into the adjacent stream into would make
 * the work into already holds wait for a render it does not wait for. */
bool hk_sync_merge_delays(struct hk_cmd_buffer *cmd, const struct hk_cs *into,
                          const struct hk_cs *from);

/* Obtain the general compute stream, ended and recreated if it is not
 * positioned after dep. The returned stream carries dep. */
struct hk_cs *hk_sync_get_cs_after(struct hk_cmd_buffer *cmd,
                                   const struct hk_sync_dep dep[HK_SYNC_NUM_SQ]);

/* Obtain the general compute stream positioned after every earlier stream in
 * scope. Unlike passing hk_sync_src_dep(..., current_cs.cs) directly to
 * hk_sync_get_cs_after(), if acquiring the stream ends or rotates the open
 * stream (or flushes a pending carrier), the returned stream also waits on
 * that newly closed stream when it falls within scope. */
struct hk_cs *hk_sync_get_cs_for_scope(struct hk_cmd_buffer *cmd,
                                       uint16_t scope);

/* End the general compute stream if it carries an end timestamp, so a query
 * command that follows cannot run before the stamp is taken. */
void hk_sync_end_cs_if_timestamped(struct hk_cmd_buffer *cmd);
void hk_sync_end_cs_if_gfx_waits(struct hk_cmd_buffer *cmd);
void hk_sync_note_as_build_end(struct hk_cmd_buffer *cmd);

/* Timestamps. */
void hk_sync_write_timestamp(struct hk_cmd_buffer *cmd,
                             VkPipelineStageFlags2 stage,
                             struct agx_timestamp_req req);
bool hk_sync_stamp_event(struct hk_cmd_buffer *cmd,
                         struct agx_timestamp_req req, uint16_t src_kinds);
void hk_sync_flush_lead_timestamp(struct hk_cmd_buffer *cmd);
void hk_sync_flush_pending_timestamp(struct hk_cmd_buffer *cmd);

/* Record the pending timestamp copies (hk_sync_state::stamp_copies) in a
 * timestamp-only compute stream positioned after the streams they read, and
 * end it. Every later first scope that names HK_SYNC_STAMP orders after
 * them; no application dependency does. */
void hk_sync_flush_stamp_copies(struct hk_cmd_buffer *cmd);

/* When pending timestamp copies are eligible to become timestamp-only carriers
 * of their own, emit those carriers before later work opens so each stamp stays
 * at its recorded position. Copies that must keep a value-copy launch stay
 * pending. */
void hk_sync_flush_stamp_copies_as_carriers(struct hk_cmd_buffer *cmd);

/* The compute stream a timestamp query reset records into: after every
 * earlier stream but other such resets (HK_SYNC_QRESET_SCOPE). Record with
 * hk_sync_state::kind_override set to HK_SYNC_QRESET, then call
 * hk_sync_query_reset_done() with the stream that holds the reset. */
struct hk_cs *hk_query_reset_cs(struct hk_cmd_buffer *cmd);
void hk_sync_query_reset_done(struct hk_cmd_buffer *cmd, struct hk_cs *cs);

/* G17P transfer writes (see hk_sync_xfer_write). Note that the transfer
 * being recorded writes into cs. */
void hk_sync_note_xfer_write(struct hk_cmd_buffer *cmd, struct hk_cs *cs);

static inline bool
hk_sync_xfer_pending(const struct hk_sync_state *st)
{
   return st->xfer_write_count || st->xfer_any;
}

static inline bool
hk_sync_xfer_pending_in_cs(const struct hk_sync_state *st,
                           const struct hk_cs *cs)
{
   if (!cs)
      return false;
   if (st->xfer_any == cs)
      return true;
   for (unsigned i = 0; i < st->xfer_write_count; ++i) {
      if (st->xfer_writes[i].cs == cs)
         return true;
   }
   return false;
}

/* Out-of-line scan of xfer_writes[]; callers use inline hk_sync_xfer_match()
 * and hk_sync_xfer_match_all() in hk_cmd_buffer.h. */
struct hk_cs *hk_sync_xfer_match_slow(const struct hk_cmd_buffer *cmd,
                                      uint64_t lo, uint64_t hi,
                                      struct hk_cs *best);

/* Order the prefix of the compute subqueue up to cs before every graphics
 * stream from now on, including the open render and its pre-graphics stream.
 * The caller has made the prefix's writes visible and closed cs to further
 * work. Drops the notes the prefix covers. */
void hk_sync_order_xfer(struct hk_cmd_buffer *cmd, struct hk_cs *cs);

/* Render pass instance boundaries. */
void hk_sync_begin_rendering(struct hk_cmd_buffer *cmd, bool resuming);
void hk_sync_first_render_stream(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_end_rendering(struct hk_cmd_buffer *cmd, bool suspending);

/* A new render pass instance continues in cs, the render stream of the
 * instance that just ended, instead of a stream of its own: the stream takes
 * on the requirements a render stream created now would, and the pass
 * bookkeeping starts as if cs had just been created for the instance. The
 * caller guarantees cs is the latest stream of the command buffer. */
void hk_sync_merge_rendering(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_undo_merge_rendering(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                  const struct hk_sync_stream *saved_sync,
                                  struct hk_cs *saved_last_non_exact_gfx_vdm);
void hk_sync_heap_used(struct hk_cmd_buffer *cmd);
void hk_sync_heap_slot_used(struct hk_cmd_buffer *cmd, uint8_t slot);
void hk_sync_promote_heap_reset(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_promote_robust_index_pre_gfx(struct hk_cmd_buffer *cmd,
                                          struct hk_cs *cs);
bool hk_sync_cs_is_deferrable_heap_reset(const struct hk_queue *queue,
                                         const struct hk_cs *cs);

/* Tile hazards: a written attachment of the pass instance being begun, then
 * the end of the list, before the instance creates its first stream. */
void hk_sync_pass_footprint(struct hk_cmd_buffer *cmd, const void *image,
                            uint32_t level, uint32_t layer0, uint32_t layer1,
                            uint32_t level_width, uint32_t level_height,
                            VkRect2D area, bool preserve_layers,
                            bool preserve_load);
void hk_sync_pass_footprint_va_spans_aspect(
   struct hk_cmd_buffer *cmd, const void *image, uint32_t level,
   uint32_t layer0, uint32_t layer1, uint32_t level_width,
   uint32_t level_height, VkRect2D area, bool preserve_layers,
   bool preserve_load, bool va_exact, bool war_eligible,
   bool shader_read_layout, bool is_zs, bool is_stencil, uint64_t va_start,
   uint64_t va_end, uint64_t sub_va_start, uint64_t sub_va_end,
   uint64_t meta_va_start, uint64_t meta_va_end);
void hk_sync_pass_footprint_va_spans_ex(
   struct hk_cmd_buffer *cmd, const void *image, uint32_t level,
   uint32_t layer0, uint32_t layer1, uint32_t level_width,
   uint32_t level_height, VkRect2D area, bool preserve_layers,
   bool preserve_load, bool va_exact, bool war_eligible,
   bool shader_read_layout, bool is_zs, uint64_t va_start, uint64_t va_end,
   uint64_t sub_va_start, uint64_t sub_va_end, uint64_t meta_va_start,
   uint64_t meta_va_end);
void hk_sync_pass_footprint_va_spans(struct hk_cmd_buffer *cmd,
                                     const void *image, uint32_t level,
                                     uint32_t layer0, uint32_t layer1,
                                     uint32_t level_width,
                                     uint32_t level_height, VkRect2D area,
                                     bool preserve_layers, bool preserve_load,
                                     bool va_exact, bool war_eligible,
                                     bool shader_read_layout, uint64_t va_start,
                                     uint64_t va_end, uint64_t sub_va_start,
                                     uint64_t sub_va_end,
                                     uint64_t meta_va_start,
                                     uint64_t meta_va_end);
void hk_sync_pass_footprint_va_layout(struct hk_cmd_buffer *cmd,
                                      const void *image, uint32_t level,
                                      uint32_t layer0, uint32_t layer1,
                                      uint32_t level_width,
                                      uint32_t level_height, VkRect2D area,
                                      bool preserve_layers, bool preserve_load,
                                      bool va_exact, bool war_eligible,
                                      bool shader_read_layout,
                                      uint64_t va_start, uint64_t va_end);
void hk_sync_pass_footprint_va(struct hk_cmd_buffer *cmd, const void *image,
                               uint32_t level, uint32_t layer0, uint32_t layer1,
                               uint32_t level_width, uint32_t level_height,
                               VkRect2D area, bool preserve_layers,
                               bool preserve_load, bool va_exact,
                               uint64_t va_start, uint64_t va_end);
void hk_sync_pass_footprint_inexact(struct hk_cmd_buffer *cmd);
void hk_sync_fold_att_barrier(struct hk_cmd_buffer *cmd);
void hk_sync_fold_barrier_skip(struct hk_cmd_buffer *cmd);
void hk_sync_fold_cdm_ro_img_barriers(struct hk_cmd_buffer *cmd);
void hk_sync_fold_def_buf_barriers(struct hk_cmd_buffer *cmd);
void hk_sync_frag_images(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                         uint64_t read_bloom);
void hk_sync_note_pass_query(struct hk_cmd_buffer *cmd);
void hk_sync_note_input_only_read(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_pass_footprints_done(struct hk_cmd_buffer *cmd);

/* The pass instance being begun changes the layout of an attachment with no
 * image barrier (hk_attachment::initial_transition): record the transition as
 * if one had, before hk_sync_pass_footprints_done(). */
void hk_sync_pass_transition(struct hk_cmd_buffer *cmd,
                             const struct vk_image *image);

/* The open pass instance's clear of the layers [layer0, layer1) of this
 * attachment level is done as a compute fill, before
 * hk_sync_replace_render(). */
void hk_sync_pass_fill(struct hk_cmd_buffer *cmd, const void *image,
                       uint32_t level, uint32_t layer0, uint32_t layer1);

/* Drop untouched depth/stencil footprints from the open pass instance before
 * FS2CS commits its compute stream, so later passes do not see the CDM stream
 * as a depth/stencil producer. When keep_stencil is true, retain stencil
 * footprints marked preserving for RAW wait calculation in
 * hk_sync_pass_footprints_done() before a final full prune prior to commit. */
void hk_sync_pass_prune_zs_footprints_ex(struct hk_cmd_buffer *cmd,
                                         bool keep_stencil);
void hk_sync_pass_prune_zs_footprints(struct hk_cmd_buffer *cmd);

/* hk_device::load_hazard_frag, false without a device (unit fixtures). */
bool hk_sync_load_hazard_frag(const struct hk_device *dev);
/* hk_device::load_hazard_frag_cdm, false without a device (unit fixtures). */
bool hk_sync_load_hazard_frag_cdm(const struct hk_device *dev);
/* An empty render `from` of the open pass instance is replaced by the compute
 * fills recorded after the position `after` of the control stream list: they
 * take over its waits and its place in the instance's footprints. */
void hk_sync_replace_render_ex(struct hk_cmd_buffer *cmd, struct hk_cs *from,
                               const struct list_head *after,
                               uint64_t read_bloom, uint8_t cdm_ro_stages);
static inline void
hk_sync_replace_render(struct hk_cmd_buffer *cmd, struct hk_cs *from,
                       const struct list_head *after)
{
   hk_sync_replace_render_ex(cmd, from, after, UINT64_MAX,
                             HK_SYNC_CDM_RO_STAGE_ALL);
}
bool hk_sync_can_reuse_fs2cs_cs_bloom_ex(const struct hk_cmd_buffer *cmd,
                                         const struct hk_cs *from,
                                         const struct hk_cs *cs,
                                         uint64_t read_bloom,
                                         uint8_t cdm_ro_stages,
                                         bool reads_stencil,
                                         bool *overlaps_cs_out);
bool hk_sync_can_merge_fs2cs_prev_cdm_ex(struct hk_cmd_buffer *cmd,
                                         const struct hk_cs *from,
                                         const struct hk_cs *cs,
                                         uint16_t stream_kinds,
                                         uint64_t read_bloom,
                                         uint8_t cdm_ro_stages,
                                         bool reads_stencil);
bool hk_sync_can_reuse_fs2cs_cs_bloom(const struct hk_cmd_buffer *cmd,
                                      const struct hk_cs *from,
                                      const struct hk_cs *cs,
                                      uint64_t read_bloom,
                                      uint8_t cdm_ro_stages,
                                      bool *overlaps_cs_out);
static inline bool
hk_sync_can_reuse_fs2cs_cs_ex(const struct hk_cmd_buffer *cmd,
                              const struct hk_cs *from, const struct hk_cs *cs,
                              bool *overlaps_cs_out)
{
   return hk_sync_can_reuse_fs2cs_cs_bloom(cmd, from, cs, UINT64_MAX,
                                           HK_SYNC_CDM_RO_STAGE_ALL,
                                           overlaps_cs_out);
}
static inline bool
hk_sync_can_reuse_fs2cs_cs(const struct hk_cmd_buffer *cmd,
                           const struct hk_cs *from, const struct hk_cs *cs)
{
   return hk_sync_can_reuse_fs2cs_cs_ex(cmd, from, cs, NULL);
}
bool hk_sync_dependency_is_att_only(const VkDependencyInfo *info);
bool hk_sync_dependency_is_disjoint_att_only(struct hk_cmd_buffer *cmd,
                                             const VkDependencyInfo *info,
                                             uint64_t dirty_bloom);
void hk_sync_replace_render_into_cs_ex(struct hk_cmd_buffer *cmd,
                                       struct hk_cs *from, struct hk_cs *cs,
                                       uint16_t stream_kinds,
                                       uint64_t read_bloom,
                                       uint8_t cdm_ro_stages);
static inline void
hk_sync_replace_render_into_cs(struct hk_cmd_buffer *cmd, struct hk_cs *from,
                               struct hk_cs *cs, uint16_t stream_kinds)
{
   hk_sync_replace_render_into_cs_ex(cmd, from, cs, stream_kinds, UINT64_MAX,
                                     HK_SYNC_CDM_RO_STAGE_ALL);
}
/* The compute fills recorded after the position `after` of the control
 * stream list write the whole of a single-level, single-layer image for a
 * clear-only pass instance that has ended (a deferred clear recorded as a
 * fill). Orders them against the other writers of the image's tiles. */
void hk_sync_flushed_fill_subresource(struct hk_cmd_buffer *cmd,
                                      const struct list_head *after,
                                      const void *image, uint32_t level,
                                      uint32_t layer, uint32_t width,
                                      uint32_t height);
void hk_sync_flushed_fill(struct hk_cmd_buffer *cmd,
                          const struct list_head *after, const void *image,
                          uint32_t width, uint32_t height);

/* The dependency of later work on the fills that replace deferred clear-only
 * render passes. The barriers recorded between such a pass and its fills do not
 * name the fills, and this stands for them. attachment_only: none of them made
 * a cleared image visible outside of attachments, and nothing else shares the
 * memory of these images. */
void hk_sync_flushed_fills_barrier(struct hk_cmd_buffer *cmd,
                                   bool attachment_only);
void hk_sync_apply_dep(struct hk_cmd_buffer *cmd, struct hk_cs *into,
                       const struct hk_sync_dep dep[HK_SYNC_NUM_SQ]);
/* Whether a submission records tile-hazard footprints, and whether the
 * queue may still be running one, so the caller fetches the completed
 * timeline point only when it can matter. */
bool hk_sync_submit_needs_completed(const struct hk_queue *queue,
                                    struct hk_cmd_buffer *const *cmdbufs,
                                    unsigned count);
bool hk_sync_submit_has_unretired_priors(const struct hk_queue *queue);
bool hk_sync_submit_needs_prior_prune(const struct hk_queue *queue,
                                      struct hk_cmd_buffer *const *cmdbufs,
                                      unsigned count,
                                      const uint64_t wait_floor[HK_SYNC_NUM_SQ],
                                      bool host_flush);

/* The driver's own resolve pass after a render: waits on the render, also on
 * the parts of a resumed one in earlier command buffers. */
void hk_sync_resolve_begin(struct hk_cmd_buffer *cmd, bool resumed);
void hk_sync_resolve_end(struct hk_cmd_buffer *cmd);

struct hk_image;
/* Return whether folding a resolve writing dst_image into cs's fragment half
 * would raise cs's existing fragment wait on the CDM subqueue (which could
 * serialize cs's fragment pass behind an independent compute or transfer
 * stream that only the separate resolve pass had to wait for). */
bool hk_sync_fold_resolve_would_raise_wait(
   struct hk_cmd_buffer *cmd, const struct hk_cs *cs, uint16_t dst_kind_mask,
   const struct hk_sync_dep *extra_dep, const struct hk_sync_dep *extra_dep_ta,
   const struct hk_image *dst_image, uint32_t level, uint32_t layer,
   uint32_t width, uint32_t height);
/* Fold a trailing vkCmdResolveImage2 or zero-draw MSAA resolve-only render pass
 * into cs's end-of-tile store_and_resolve: applies pending dst_kind_mask waits
 * (plus any extra incoming dependencies captured on a dropped resolve-only
 * stream) to cs's fragment half, records dst_image's tile footprint and
 * attachment bloom, and adds dst_kind_mask to cs's sync kinds for subsequent
 * dependencies. */
void hk_sync_fold_resolve_ex(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                             uint16_t dst_kind_mask,
                             const struct hk_sync_dep *extra_dep,
                             const struct hk_sync_dep *extra_dep_ta,
                             const struct hk_image *dst_image, uint32_t level,
                             uint32_t layer, uint32_t width, uint32_t height);
void hk_sync_fold_resolve(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                          const struct hk_image *dst_image, uint32_t level,
                          uint32_t layer, uint32_t width, uint32_t height);

/* Transfer entry points bracket their recording so the streams they create
 * belong to the transfer stage class. Defined in hk_cmd_buffer.h. */

/* Submission: resolve every stream's barrier fields for one ioctl payload.
 * cmdbufs are the command buffers in submission order; first_cdm_is_flush
 * says the payload opens with a driver-added compute command that every
 * command must run after; chain_first says the commands must transitively
 * follow the first hardware command (the kernel attaches the ioctl's input
 * syncs only to it).
 *
 * A command buffer may occur more than once in cmdbufs, and its streams then
 * resolve differently at each occurrence. Unless out is NULL, it receives
 * one entry per stream occurrence in submission order. Simultaneous-use
 * command buffers require out and keep their recorded streams immutable.
 * *tail_raised_out says whether the queue tail rose where it orders a later
 * submission's leading top-of-pipe timestamp (hk_queue::drm.last_tail_point).
 */
bool hk_sync_resolve_submit_ex(struct hk_queue *queue,
                               struct hk_cmd_buffer *const *cmdbufs,
                               unsigned count, bool first_cdm_is_flush,
                               bool chain_first, uint64_t completed,
                               struct hk_sync_resolved *out,
                               bool *tail_raised_out);
bool hk_sync_resolve_submit(struct hk_queue *queue,
                            struct hk_cmd_buffer *const *cmdbufs,
                            unsigned count, bool first_cdm_is_flush,
                            bool chain_first, uint64_t completed,
                            struct hk_sync_resolved *out);

/* The kinds whose priors on subqueue `sq` hk_sync_resolve_submit() resolves
 * to a wait, at the first command buffer of the next submission on `q`: a
 * prior of any other kind is no wait. Each command buffer adds
 * hk_sync_cmd_kinds() for those after it in the submission. A driver-added
 * flush opening the payload (first_cdm_is_flush) is not counted. */
uint16_t hk_sync_queue_kinds(const struct hk_sync_queue *q, unsigned sq);

/* The classes whose requirement carried on subqueue sq goes beyond the one
 * that compute and transfer streams of the next submission both take anyway.
 * Only through these does a chain (hk_sync_chain_kinds()) add a wait to such a
 * stream. */
uint16_t hk_sync_queue_carried(const struct hk_sync_queue *q, unsigned sq);

/* Raise persistent exact-prior queue tails (and sem_wait_floor for layout
 * transitions) for lowered same-queue semaphore waits after retiring ordinals
 * through `completed`. Does not clobber tail_cdm_img_bloom. Sets
 * *stamp_raised_out when the top-of-pipe stamp tail rose on either subqueue. */
void hk_sync_apply_wait_tails(
   struct hk_sync_queue *q, uint64_t completed,
   const uint64_t wait_tail[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ],
   const uint64_t wait_any_floor[HK_SYNC_NUM_SQ], bool *stamp_raised_out);

/* What the barriers of command buffers merged into one command make each
 * destination class wait for on each subqueue. */
struct hk_sync_tails {
   /* The kinds the barriers name, and those they chain to, with the stages that
    * chains to work before the run continue from (HK_SYNC_CHAIN_STAGES). */
   uint16_t kinds[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];
   /* Those that a barrier only chains to, in an earlier member. */
   uint16_t chained[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];
};

/* Command buffers merged into one command resolve as one. For later work and
 * for the renders in it, the merged command keeps the chains between the
 * barriers of its members (hk_render_pack_add_ex()). For the compute work it
 * moves, and for work it does not know, a chain from one member to the next can
 * lose a wait. Note the barriers of each member, and end the run before a
 * stream that would lose one. Barrier-only command buffers are folded into the
 * packet directly by render_pack_fold_bridge_reqs(); hk_sync_tails_chain() is
 * kept for unit-test coverage of raw tail chaining.
 * `inside` are the kinds of the members' work on each subqueue that the merged
 * command does not order by itself, and `sqs` the subqueues on which the stream
 * can lose a wait. The kinds of work do not tell a member from work before the
 * run, so this can end a run that loses nothing. */
void hk_sync_note_tails(struct hk_sync_tails *tails,
                        const struct hk_cmd_buffer *cmd);
bool hk_sync_stream_chains(const struct hk_sync_tails *tails,
                           const uint16_t inside[HK_SYNC_NUM_SQ],
                           const struct hk_cs *cs, unsigned sqs);
bool hk_sync_tails_chain(const struct hk_sync_tails *tails,
                         const uint16_t inside[HK_SYNC_NUM_SQ],
                         const struct hk_cmd_buffer *cmd);

/* The barrier fields of the compute command that ends a submission with the
 * host flush its command buffers deferred (hk_sync_defer_host_flush()),
 * called after hk_sync_resolve_submit(). With exact priors it follows the
 * latest command of each of `kinds` and every requirement still carried, on
 * both subqueues and earlier submissions included, and the submission's last
 * command on each subqueue it has commands on, as legacy prefixes do; with
 * none there, legacy prefixes follow every earlier command. A flush that
 * trails render-dependent compute work then names a render too, so the
 * kernel takes it behind a render dependency like that work instead of as a
 * command with no dependency. base holds the
 * ordinals before the submission, count its commands on each subqueue. With
 * exact priors it also takes the flush's ordinal; false if that overflows.
 * The flush is no later command's source: no kind names it. */
bool hk_sync_host_flush_prefix(struct hk_sync_queue *q, uint16_t kinds,
                               const uint64_t base[HK_SYNC_NUM_SQ],
                               const uint32_t count[HK_SYNC_NUM_SQ],
                               uint16_t barrier[HK_SYNC_NUM_SQ],
                               uint64_t prior[HK_SYNC_NUM_SQ]);
uint16_t hk_sync_cmd_kinds(const struct hk_cmd_buffer *cmd, unsigned sq);
void hk_sync_assign_submit_slots(struct hk_cmd_buffer *cmd);

bool hk_sync_can_defer_unordered_start_ts(struct hk_cmd_buffer *cmd);

/* For each old CDM prefix, the surviving prefix length and the absolute
 * CDM and VDM dependencies inherited from removed copies. */
struct hk_sync_cdm_remap {
   uint32_t index;
   uint64_t prior;
   uint64_t vdm;
};

/* For each old VDM prefix, the surviving prefix length and the absolute
 * prior-submit VDM and CDM dependencies inherited from stripped dead clears. */
struct hk_sync_vdm_remap {
   uint32_t index;
   uint64_t prior;
   uint64_t cdm;
};

/* Snapshot of pre-resolve queue VDM ordinals so stripping a leading dead clear
 * VDM (mapped prefix 0) never drops unretired pre-submit VDM ordinals. */
struct hk_sync_vdm_pre_state {
   uint64_t last_abs[HK_SYNC_NUM_KINDS];
   uint64_t tail[HK_SYNC_NUM_KINDS];
   uint64_t tail_vtx_indirect;
   uint64_t tail_cdm_vdm_ta;
   uint64_t tail_buf_mem_linear_img;
   uint64_t heap_slot[HK_HEAP_SLOTS];
   uint64_t recent_vdm_att_evicted;
};

static inline void
hk_sync_capture_vdm_pre_state(const struct hk_sync_queue *q,
                              struct hk_sync_vdm_pre_state *out)
{
   for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
      out->last_abs[k] = q->last_absolute[k][HK_SYNC_VDM];
      out->tail[k] = q->tail[k][HK_SYNC_VDM];
   }
   out->tail_vtx_indirect = q->tail_vtx_indirect[HK_SYNC_VDM];
   out->tail_cdm_vdm_ta = q->tail_cdm_vdm_ta;
   out->tail_buf_mem_linear_img = q->tail_buf_mem_linear_img[HK_SYNC_VDM];
   for (unsigned hs = 0; hs < HK_HEAP_SLOTS; ++hs)
      out->heap_slot[hs] = q->last_heap_slot[hs][HK_SYNC_VDM];
   out->recent_vdm_att_evicted = q->recent_vdm_att_evicted;
}

bool hk_sync_prepare_host_qcopies(struct hk_queue *queue, unsigned stream_count,
                                  uint32_t cdm_count);

bool hk_sync_resolve_host_qcopies(
   struct hk_queue *queue, struct hk_cmd_buffer *const *cmdbufs, unsigned count,
   bool first_cdm_is_flush, bool chain_first, uint64_t completed,
   uint32_t *sq_cdm_count, unsigned stream_count, const bool *strip_mask,
   unsigned stripped_count, bool *tail_raised_out);

/* Strip CDM streams marked in strip_mask[] (host-CPU async query copies) from
 * an exact-prior submission after hk_sync_resolve_submit_ex(). Remaps
 * remaining CDM barriers/priors, propagates transitive VDM and earlier-submit
 * CDM dependencies from stripped streams, and updates queue->sync ordinals and
 * *sq_cdm_count. The caller supplies *sq_cdm_count + 1 map entries.
 * Returns the number of stripped CDM streams. */
unsigned hk_sync_strip_host_qcopies(
   struct hk_sync_queue *q, struct hk_cmd_buffer *const *cmdbufs,
   unsigned cmdbuf_count, bool first_cdm_is_flush,
   const uint64_t prior_base[HK_SYNC_NUM_SQ], uint32_t *sq_cdm_count,
   struct hk_sync_resolved *resolved, unsigned stream_count,
   const bool *strip_mask, struct hk_sync_cdm_remap *map);

/* Strip VDM streams marked in strip_vdm_mask[] (fullscreen copy passes fused
 * into the immediately preceding producer render's dual_store_rt0 EOT) from an
 * exact-prior submission after hk_sync_resolve_submit_ex() /
 * hk_sync_resolve_host_qcopies(). Hoists each stripped copy pass's pre-producer
 * VDM and CDM dependencies onto the producer's fragment half (splitting TA/frag
 * so tiling is not stalled), remaps remaining VDM barriers/priors, updates
 * queue->sync VDM ordinals (including recent_vdm_att and retired[] under undo),
 * and updates *sq_vdm_count. The caller supplies *sq_vdm_count + 1 entries in
 * vdm_map[]. Returns the number of stripped VDM streams. */
unsigned hk_sync_strip_fused_copy_vdms(
   struct hk_sync_queue *q, struct hk_cmd_buffer *const *cmdbufs,
   unsigned cmdbuf_count, const uint64_t prior_base[HK_SYNC_NUM_SQ],
   uint32_t *sq_vdm_count, struct hk_sync_resolved *resolved,
   unsigned stream_count, const bool *strip_vdm_mask, uint32_t *vdm_map);

/* Strip standalone/coalesced zero-draw dead clear VDM streams marked in
 * strip_vdm_mask[] from an exact-prior submission after
 * hk_sync_resolve_submit_ex() / hk_sync_strip_fused_copy_vdms(). Remaps
 * surviving VDM barriers/priors (including TA-split deps), propagates
 * transitive prior-submit VDM and CDM dependencies from stripped VDMs,
 * updates queue->sync VDM/CDM ordinals (clamping against pre_vdm when a
 * leading VDM is stripped so unretired pre-submit VDM ordinals are never
 * dropped), zeroes stripped entries in recent_vdm_att, and updates
 * *sq_vdm_count. The caller supplies *sq_vdm_count + 1 entries in vdm_map[].
 * Returns the number of stripped VDM streams. */
unsigned hk_sync_strip_dead_clear_vdms(
   struct hk_sync_queue *q, struct hk_cmd_buffer *const *cmdbufs,
   unsigned cmdbuf_count, const uint64_t prior_base[HK_SYNC_NUM_SQ],
   uint32_t *sq_vdm_count, struct hk_sync_resolved *resolved,
   unsigned stream_count, const bool *strip_vdm_mask,
   struct hk_sync_vdm_remap *vdm_map,
   const struct hk_sync_vdm_pre_state *pre_vdm);

/* Per-stream absorbed end timestamps attached at submit time: up to 1 primary
 * end-timestamp slot (ts.end / ts_frag.end) plus 8 kernel end-timestamp copy
 * slots (ts_end_copies[8] / ts_frag_end_copies[8]). */
#define HK_SYNC_ABSORB_MAX_TS 9u

struct hk_sync_absorbed_slot {
   uint64_t addr;
   uint32_t handle;
   uint32_t offset_B;
};

struct hk_sync_absorbed_ts {
   uint8_t count;
   struct hk_sync_absorbed_slot ts[HK_SYNC_ABSORB_MAX_TS];
};

/* Snapshot of pre-resolve queue CDM ordinals so absorbing a leading CDM
 * carrier (mapped prefix 0) onto a preceding VDM stream never drops unretired
 * pre-submit CDM ordinals. */
struct hk_sync_cdm_pre_state {
   uint64_t last_abs[HK_SYNC_NUM_KINDS];
   uint64_t tail[HK_SYNC_NUM_KINDS];
   uint64_t tail_vtx_indirect;
   uint64_t tail_buf_mem_linear_img;
   uint64_t heap_slot[HK_HEAP_SLOTS];
};

static inline void
hk_sync_capture_cdm_pre_state(const struct hk_sync_queue *q,
                              struct hk_sync_cdm_pre_state *out)
{
   for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
      out->last_abs[k] = q->last_absolute[k][HK_SYNC_CDM];
      out->tail[k] = q->tail[k][HK_SYNC_CDM];
   }
   out->tail_vtx_indirect = q->tail_vtx_indirect[HK_SYNC_CDM];
   out->tail_buf_mem_linear_img = q->tail_buf_mem_linear_img[HK_SYNC_CDM];
   for (unsigned hs = 0; hs < HK_HEAP_SLOTS; ++hs)
      out->heap_slot[hs] = q->last_heap_slot[hs][HK_SYNC_CDM];
}

/* Find the leading VDM stream in `cmd` eligible for submit-time leading
 * timestamp detachment (at least `min_draws` draws), or NULL. */
const struct hk_cs *hk_sync_find_deferred_lead_ts(
   const struct hk_cmd_buffer *cmd, unsigned min_draws);

/* Build an ephemeral submission-owned wrapper command buffer copying `source`
 * without mutating it, detaching `target_cs`'s deferred leading timestamp onto
 * a barrier-only CDM carrier inserted immediately before `target_cs` (after
 * any pre-graphics CDM streams of `target_cs`) and restoring `target_cs`'s
 * pre-fold vertex-half (TA) dependencies. `cs_storage` must hold at least
 * `list_length(&source->control_streams) + 1` entries. */
bool hk_sync_build_lead_ts_detached_cb(
   struct hk_cmd_buffer *wrapper, struct hk_cs *cs_storage,
   const struct hk_cmd_buffer *source, const struct hk_cs *target_cs,
   uint64_t carrier_addr, void *carrier_cpu, size_t carrier_len,
   unsigned *count_out);

struct hk_sync_absorb_opts {
   /* Allow absorbing bare CDM timestamp carriers onto immediately preceding
    * VDM renders (ts_frag.end and/or ts_frag_end_copies[8]) with strict
    * cross-engine and render monotonicity guards. */
   bool allow_vdm_absorb;
   /* Kernel advertises DRM_ASAHI_FEATURE_RENDER_TIMESTAMP_COPIES (8 copy slots
    * in drm_asahi_cmd_render::ts_frag_end_copies). */
   bool render_ts_copies;
   /* Kernel advertises DRM_ASAHI_FEATURE_COMPUTE_TIMESTAMP_COPIES (8 copy slots
    * in drm_asahi_cmd_compute::ts_end_copies). */
   bool compute_ts_copies;
   /* Caller has already scheduled host-published alias fanout for streams with
    * timestamp_end_aliases, so bare carriers carrying aliases may absorb too. */
   bool allow_aliased_carriers;
   /* Kernel advertises DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL, so independent
    * compute commands may run concurrently across firmware compute channels. */
   bool multi_channel_cdm;
   /* Once the preceding command has no timestamp slot left, drop a carrier
    * whose query is copied later in the same submission and let that copy
    * read the preceding command's end timestamp (struct hk_stamp_redirect).
    * The caller flushes the patched tables, and records each dropped
    * carrier's query as pending. */
   bool redirect_stamps;
   /* Optional per-stream mask of streams already stripped before this pass
    * (e.g. host query copies / host query resets). */
   const bool *skip_mask;
   /* Optional pre-submit CDM ordinal state for unretired prior preservation. */
   const struct hk_sync_cdm_pre_state *pre_cdm;
};

/* Absorb bare CDM timestamp carriers into the immediately preceding CDM or VDM
 * command in the same submission when that command has free primary or kernel
 * end-timestamp copy capacity and already satisfies the carrier's dependencies
 * and monotonicity invariants. Must run immediately after
 * hk_sync_resolve_submit_ex() / hk_sync_resolve_host_qcopies() (while
 * queue->sync.undo is active) and before hk_sync_host_flush_prefix(). Updates
 * resolved[], queue->sync ordinals, and *sq_cdm_count without mutating any
 * recorded hk_cmd_buffer or hk_cs. Returns the number of absorbed CDM
 * commands. */
unsigned hk_sync_absorb_bare_stamp_carriers_ex(
   struct hk_sync_queue *q, struct hk_cmd_buffer *const *cmdbufs,
   unsigned cmdbuf_count, bool first_cdm_is_flush, const struct hk_cs *uts_cs,
   bool ts_carrier, const uint64_t prior_base[HK_SYNC_NUM_SQ],
   uint32_t *sq_cdm_count, struct hk_sync_resolved *resolved,
   unsigned stream_count, bool *absorbed_mask,
   struct hk_sync_absorbed_ts *absorbed_ts,
   const struct hk_sync_absorb_opts *opts);

/* Write the redirect tables (struct hk_stamp_redirect) of every timestamp copy
 * in the command buffers back to memory, clearing them first if asked. Clear
 * before each submission: an earlier one of the same command buffer may have
 * redirected queries whose carriers are kept this time. */
void hk_sync_write_stamp_redirects(struct hk_cmd_buffer *const *cmdbufs,
                                   unsigned cmdbuf_count, bool clear);

/* Compatibility wrapper performing single-slot untimestamped-CDM absorption. */
unsigned hk_sync_absorb_bare_stamp_carriers(
   struct hk_sync_queue *q, struct hk_cmd_buffer *const *cmdbufs,
   unsigned cmdbuf_count, bool first_cdm_is_flush, const struct hk_cs *uts_cs,
   bool ts_carrier, const uint64_t prior_base[HK_SYNC_NUM_SQ],
   uint32_t *sq_cdm_count, struct hk_sync_resolved *resolved,
   unsigned stream_count, bool *absorbed_mask,
   struct agx_timestamp_req *absorbed_ts);

/* Test helper: verify recent_conflict() bloom/indexed fast path matches the
 * unindexed linear reference scan on `q` for footprint `fp` at `completed`. */
bool hk_sync_test_recent_conflict_parity(const struct hk_sync_queue *q,
                                         const struct hk_sync_footprint *fp,
                                         uint64_t completed,
                                         uint8_t *engines_out,
                                         uint8_t *frag_only_out);
