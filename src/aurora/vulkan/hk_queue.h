/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hk_gpu_waits.h"
#include "hk_agx3b_storage_decomp.h"
#include "hk_pack.h"
#include "hk_private.h"
#include "hk_queue_flush.h"
#include "hk_sync.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "c11/threads.h"
#include "vk_queue.h"

struct hk_device;
struct vk_command_pool;
struct hk_pack_cache;
struct hk_packed_submit;
struct hk_render_packet;

void hk_apply_zls_depth_only(const struct agx_device *dev,
                             const struct hk_cs *cs,
                             struct drm_asahi_cmd_render *c);

static inline void
hk_queue_apply_absorbed_timestamps(const struct hk_sync_absorbed_ts *abs,
                                   struct drm_asahi_timestamp *primary_end,
                                   struct drm_asahi_timestamp end_copies[8],
                                   bool allow_copies)
{
   (void)allow_copies;
   unsigned copy_idx = 0;
   for (unsigned a = 0; a < abs->count; ++a) {
      const struct drm_asahi_timestamp ts = {
         .handle = abs->ts[a].handle,
         .offset = abs->ts[a].offset_B,
      };
      assert(ts.handle != 0);
      if (!primary_end->handle) {
         *primary_end = ts;
      } else {
         assert(allow_copies);
         assert(copy_idx < 8u);
         end_copies[copy_idx++] = ts;
      }
   }
}

/* Queues advertised per family when the kernel reports independent queues
 * (DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES), and the most Vulkan queues of one
 * device that keep a kernel queue of their own (hk_queue_independent_budget()).
 */
#define HK_ADVERTISED_QUEUES 8u

/* How many submissions may stall on the GPU waiting for a queue's host worker
 * to copy timestamp aliases (within HK_HOST_TS_ALIAS_WAIT_WINDOW worker jobs of
 * each other) before the queue permanently writes them with commands of its
 * own. */
#define HK_HOST_TS_ALIAS_MAX_WAITS   4
#define HK_HOST_TS_ALIAS_WAIT_WINDOW 64

struct hk_host_qcopy_worker {
   mtx_t lock;
   cnd_t work_cond;
   cnd_t done_cond;
   bool lock_init;
   bool started;
   bool stop;
   bool disabled;
   int32_t stop_atomic;
   thrd_t thread;

   /* Host-signalled DRM timeline syncobj for this queue, initialized to point
    * 1 when dev->host_qcopy_enabled. Each armed host-qcopy job (including
    * trailing-signal barrier jobs while inflight > 0) advances next_point; the
    * worker signals timeline_syncobj at host_point via
    * DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL only after destination writes are
    * published with a release fence. */
   uint32_t timeline_syncobj;
   uint64_t next_point;
   uint64_t completed_point;
   int32_t inflight;
   /* Active jobs that write application VkBuffers (op_count > 0). */
   int32_t op_inflight;
   /* Active jobs that write VkBuffers (op_count > 0) or own deferred user
    * output signals (signal_count > 0), requiring subsequent deferred-signal
    * submissions on this queue to FIFO-defer their signals behind the worker.
    * Pure ts_alias jobs with signal_count == 0 do not increment this counter. */
   int32_t signal_barrier_inflight;
   /* Submissions that stalled on the GPU waiting for timestamp aliases this
    * worker had yet to copy, and the last counted job's host_point; see
    * HK_HOST_TS_ALIAS_MAX_WAITS. */
   uint32_t ts_alias_waits;
   uint64_t ts_alias_wait_point;

   /* Active struct hk_host_qcopy_job nodes in FIFO order. */
   struct list_head jobs;

   uint64_t stats_offloaded_jobs;
   uint64_t stats_offloaded_cs;
   uint64_t stats_offloaded_ops;
   uint64_t stats_fallback_cs;
   uint64_t stats_fb_nonpure;
   uint64_t stats_fb_same_war;
   uint64_t stats_fb_same_waw;
   uint64_t stats_fb_other;
   uint64_t stats_conflict_waits;
   uint64_t stats_conflict_war_ts;
   uint64_t stats_conflict_war_qa;
   uint64_t stats_conflict_waw_dst;
   uint64_t stats_conflict_waw_untracked;
   uint64_t stats_conflict_waw_range;
   uint64_t stats_conflict_waw_imm;
   uint64_t stats_conflict_alias;
   uint64_t stats_conflict_events;
   uint64_t stats_conflict_bda;
   uint64_t stats_demoted_mems;
   /* Highest CDM ordinal on this queue that wrote to a potential host_qcopy
    * destination without a memory-scoped visibility flush (relevant only on
    * hk_cdm_host_flush_needed() chips without COMPUTE_VISIBLE_COMPLETION),
    * plus the timeline point of the host flush that published it (for
    * cross-queue readers). */
   uint64_t unpublished_dst_write_cdm;
   uint64_t unpublished_flush_point;
   /* Per-queue tracking of unflushed BDA-writing CDM streams (and the
    * qcopy_bda_seq at submit time) so a subsequent host flush clears them
    * without permanently disqualifying host_qcopy. */
   uint64_t unpublished_bda_cdm;
   uint64_t unpublished_bda_seq;
   uint64_t unpublished_bda_flush_point;
   uint64_t unpublished_bda_flush_seq;
   /* This queue's slot in struct hk_qcopy_clock, and the number of VkBuffer
    * copy jobs it has enqueued (hk_host_qcopy_job::op_seq of the last). */
   uint32_t clock_slot;
   uint64_t op_seq;
   /* Copy jobs that happen-before this queue's next submission through the
    * semaphores it waited on (hk_gpu_waits.h). The second scope of a wait holds
    * all later submissions, so this only grows. Guarded by the queue lock. */
   bool has_causal;
   struct hk_qcopy_clock causal;
   /* True after a submission on this queue waited on any semaphore without
    * emitting a memory-scoped CDM host flush; prevents host_flush elision from
    * dropping a flush required for another queue's writes. */
   bool foreign_wait_unflushed;
};

/* Kernel queues one hk_queue may spread its independent work over. */
#define HK_QUEUE_SIBLINGS_MAX 4

/* Per-queue ring of private binary syncobjs tracking asynchronous submissions
 * (DRM_ASAHI_QUEUE_CREATE_ASYNC_SUBMIT), sized above the kernel's per-queue
 * depth (32). Must be a power of two. */
#define HK_ASYNC_FENCE_RING 64u

/* Render stages with ray-query scratch, in drm_asahi_queue_create
 * render_scs_layout order. */
#define HK_RENDER_RQ_VERTEX   (1u << 0)
#define HK_RENDER_RQ_FRAGMENT (1u << 1)

#define HK_HOST_SEQ_MAX_SLOTS 64

struct hk_host_seq_slot {
   uint64_t signalled_value;
   uint64_t drm_gen; /* even = stable, odd = drm_id transition in progress */
   uint32_t drm_id;
   uint32_t generation; /* odd = active, even = retired/free */
   bool sib_used;
};

struct hk_queue {
   struct vk_queue vk;

   struct {
      /* Asahi kernel queue ID, UINT32_MAX until the first GPU submission. */
      uint32_t id;

      /* The render stages (HK_RENDER_RQ_*) whose ray-query scratch the
       * kernel queue reserves, which sizes its render free list. Only a
       * queue that runs such a render gets one, and only for the stages it
       * has run ray queries in: each stage's reservation scales with the
       * GPU core count, and the kernel places every queue's free list as
       * one contiguous block in one bounded window. */
      uint8_t render_rq;

      /* Whether the active kernel queue accepted
       * DRM_ASAHI_QUEUE_CREATE_ASYNC_SUBMIT. */
      bool async_submit;

      /* Timeline syncobj backing the queue */
      uint32_t syncobj;

      /* Ring-idx used with virtgpu, equal to priority + 1 */
      uint32_t virt_ring_idx;

      /* Current maximum timeline value for the queue's syncobj. If the
       * syncobj's value equals timeline_value, then all work is complete.
       */
      uint64_t timeline_value;

      /* Highest timeline point already submitted to the kernel on this queue
       * (published under dev->pack_atomics_lock after DRM_IOCTL_ASAHI_SUBMIT),
       * plus the latest submitted point carrying packed global atomics and
       * whether the latest submitted point carried an external/unproven wait. */
      uint64_t submitted_timeline_value;
      uint64_t packed_atomic_point;
      bool has_pending_ext_wait;

      /* The highest timeline value a host wait or syncobj query has seen
       * signalled, updated monotonically via hk_queue_note_signalled(). Every
       * value at or below it is complete. */
      uint64_t signalled_value;
      /* Monotonic timestamp (ns) and highest timeline point covered by it,
       * advanced monotonically by hk_queue_note_signalled() before publishing
       * signalled_value so observed-duration retirement never uses a stale
       * timestamp from an earlier point. */
      uint64_t signalled_ns;
      uint64_t signalled_ns_point;

      /* Dedicated timeline syncobj holding waits from submissions without
       * control streams (queue_submit_empty()). Keeping them off
       * queue->drm.syncobj prevents this queue's own prior GPU work from
       * chaining into an empty wait's fence and forcing self-waits. */
      uint32_t empty_wait_syncobj;

      /* Current maximum timeline value for empty_wait_syncobj. */
      uint64_t empty_wait_value;

      /* Latest point on empty_wait_syncobj that received the waits of a
       * submission without control streams (queue_submit_empty()), 0 once it
       * is known complete. Later kernel submissions of this queue wait for it. */
      uint64_t empty_wait_point;

      /* Highest empty_wait_point already folded into queue->drm.syncobj by an
       * empty submission that also signalled outputs. */
      uint64_t empty_wait_folded_point;

      /* Lazily created timeline syncobj holding waits from empty batches of
       * vkQueueBindSparse() (queue_submit_empty()). Keeping them separate from
       * empty_wait_syncobj lets sparse image SSTT flushes honor earlier-batch
       * sparse waits (and signals) without pulling in unrelated vkQueueSubmit()
       * empty waits or renders. */
      uint32_t sparse_wait_syncobj;
      uint64_t sparse_wait_value;
      uint64_t sparse_wait_point;
      uint64_t sparse_wait_folded_point;
      uint64_t sparse_wait_external_point;

      /* Latest queue->drm.syncobj timeline point that an empty sparse batch
       * signalled from (for example, while an earlier SSTT flush was still
       * pending). A following non-cumulative flush_sstt waits on it so a final
       * fence cannot overtake an earlier batch's semaphore signal. */
      uint64_t sparse_signal_point;

      /* Highest queue->drm.syncobj timeline point installed outside a primary
       * queue KICK (e.g. queue_submit_empty transfer or sibling kernel queue);
       * while signalled_value < non_kick_timeline_point, timeline queries fall
       * back to drmSyncobjQuery instead of the queue progress page. */
      uint64_t non_kick_timeline_point;

      /* Primary kernel-queue CDM ordinal and queue timeline point of the
       * latest sparse SSTT-invalidate flush submitted on this queue, cleared
       * to 0 once observed complete. Preserves FIFO ordering between
       * back-to-back sparse image binds on the same queue without waiting on
       * unrelated renders or computes from vkQueueSubmit(). */
      uint64_t last_sstt_flush_cdm_ord;
      uint64_t last_sstt_flush_point;

      /* Latest empty_wait_syncobj point transferred from an unsignalled wait
       * not proven pure device-internal GPU-submitted; 0 once complete. */
      uint64_t empty_wait_external_point;

      /* Latest queue->drm.syncobj point submitted with an unsignalled wait not
       * proven pure device-internal GPU-submitted; 0 once complete. */
      uint64_t external_wait_point;

      /* Dedicated timeline syncobj holding copies of materialized external
       * wait fences from non-empty submissions (created only when
       * dev->host_qreset_enabled), so host-side timestamp reset checks observe
       * external wait completion without waiting for the entire GPU submission
       * to retire. ext_wait_covered_point records the queue timeline_value
       * whose external waits are covered by ext_wait_pending_point. */
      uint32_t ext_wait_syncobj;
      uint64_t ext_wait_value;
      uint64_t ext_wait_pending_point;
      uint64_t ext_wait_covered_point;

      /* Latest timeline point of a submission carrying commands on each
       * subqueue (VDM / CDM), cleared to 0 once observed complete. Used so a
       * leading TOP_OF_PIPE timestamp on one subqueue takes the ordered
       * carrier whenever the other subqueue still has incomplete work. */
      uint64_t last_sq_point[HK_SYNC_NUM_SQ];

      /* The point that completes the renders ahead of the latest same-queue
       * semaphore wait that became a prior floor (hk_gpu_waits.h). */
      uint64_t wait_floor_render_point;

      /* Latest timeline point of a submission with a compute command that does
       * not publish its writes to the CPU by its end
       * (hk_cmd_buffer::state.unpublished_cdm). */
      uint64_t unpublished_cdm_point;

      /* Latest timeline point of a submission ending with a render whose
       * shader stores need end-of-render cache maintenance to finish before
       * subsequent GPU work starts (agx_chip_render_stores_need_host_drain()),
       * cleared once waited on or observed complete. */
      uint64_t render_stores_drain_point;

      /* Latest timeline point of a submission carrying a GPU query reset
       * (vkCmdResetQueryPool), cleared to 0 once observed complete. A submit
       * that ends with compute after a reset clears the queue tail, yet its
       * reset may still be running when the next submit's leading TOP_OF_PIPE
       * start stamp would latch. */
      uint64_t last_query_reset_point;

      /* Latest timeline point of a submission that raised the part of the
       * queue barrier tail (queue->sync.tail) a leading TOP_OF_PIPE
       * timestamp is ordered after (stamp_tail() in hk_sync.c), cleared to 0
       * once observed complete. Because queue->sync.tail holds monotonic
       * ordinals that never reset to 0, tracking its timeline point lets
       * leading TOP_OF_PIPE timestamps re-engage the fast path once the
       * barrier's source work has finished. */
      uint64_t last_tail_point;

      /* Latest timeline point of a submission using VkEvent commands, cleared
       * to 0 once observed complete. While live, host-CPU query copy stays on
       * the GPU so a conflicting submit cannot block a host vkSetEvent(). */
      uint64_t last_event_point;

      /* Latest timeline point of a submission containing a host-signaled
       * VkEvent wait (alias_host_wait), cleared atomically to 0 once observed
       * complete. While live, subsequent CBs submitted on any device queue
       * eagerly patch their late-descriptor lazy-twin sites to full emulation
       * because the host may create a custom-border sampler or minLod > base
       * image view before calling vkSetEvent(). */
      uint64_t pending_host_wait_point;

      /* Latest timeline / empty-wait points of a submission carrying a wait
       * the kernel had no fence for, cleared atomically to 0 once observed
       * complete. While live, subsequent CBs submitted on any device queue
       * eagerly patch their late-descriptor lazy-twin sites to full emulation
       * because the host may create a custom-border sampler or minLod > base
       * image view and update late descriptors before signalling the
       * semaphore. This point and pending_host_wait_point are UINT64_MAX while
       * such a submission is being made. */
      uint64_t pending_external_wait_point;
      uint64_t pending_empty_external_wait_point;
      uint64_t pending_sparse_external_wait_point;

      /* The same for any unsignalled wait not proven pure device-internal GPU
       * work, whether or not the kernel had its fence. While live,
       * cover_inputs_ready stays off on dependent submissions. When
       * ext_wait_syncobj tracks a materialized external wait directly,
       * unsignalled_ext_wait_point observes the wait fence itself without
       * waiting for the GPU submission to retire; uncovered waits fall back to
       * unsignalled_uncovered_wait_point. */
      uint64_t unsignalled_wait_point;
      uint64_t unsignalled_uncovered_wait_point;
      uint64_t unsignalled_ext_wait_point;
      uint64_t unsignalled_empty_wait_point;
      uint64_t unsignalled_sparse_wait_point;
      bool last_submit_ext_wait_tracked;
      bool last_submit_ext_wait_uncovered;
      uint64_t last_submit_ext_wait_point;
   } drm;

   /* Host-CPU async query copy worker state for this queue. */
   struct hk_host_qcopy_worker host_qcopy;

   /* M5 submissions whose command memory is still pinned, oldest first
    * (hk_cmd_pool.c), and the number of reaps since the oldest was last
    * seen complete. Guarded by the device's cmd_pending_lock; cmd_link is
    * in the device's cmd_pending_queues while cmd_pending is not empty. */
   struct list_head cmd_pending;
   struct list_head cmd_link;
   unsigned cmd_stalled;

   /* In-flight asynchronous submissions (guarded by dev->async_fences.lock).
    * Each async ioctl publishes syncobjs[tail & (RING - 1)] before issuing
    * DRM_IOCTL_ASAHI_SUBMIT and appends it as a binary out_sync;
    * hk_device_check_async_fences() inspects entries from head so late worker
    * errors surface as VK_ERROR_DEVICE_LOST even when vm_status_mirror stays
    * zero, no further submission follows, or a concurrent waiter observes the
    * API signal before the submit ioctl returns. */
   struct {
      struct list_head link;
      uint32_t syncobjs[HK_ASYNC_FENCE_RING];
      bool has_fence[HK_ASYNC_FENCE_RING];
      bool submitting[HK_ASYNC_FENCE_RING];
      bool checked[HK_ASYNC_FENCE_RING];
      uint64_t head;
      uint64_t tail;
      bool linked;
   } async_fences;

   /* Device-lifetime command storage for the G17P SSTT maintenance encoder.
    * Sparse image remaps submit this record before their signal operations. */
   struct agx_bo *g17p_sstt_flush_bo;

   /* Lazy command storage for an ordered end-stamp carrier when a leading
    * TOP_OF_PIPE timestamp cannot safely ride on the first command's start. */
   struct agx_bo *ts_carrier_bo;

   /* Lazy command storage for the memory-scoped cache flush that ends a
    * submission whose command buffers deferred host availability
    * (hk_sync_defer_host_flush()). */
   struct agx_bo *host_flush_bo;

   /* Kinds of streams this queue has ever run, see hk_sync.h. */
   struct hk_sync_queue sync;
   /* Counts restarts of sync's ordinals (a new kernel queue or sibling use):
    * a binary semaphore's record of them is only valid in its generation
    * (hk_gpu_waits.h). */
   uint64_t gpu_wait_generation;

   /* Highest Gen1 AS table patch generation this queue has ordered after. */
   uint64_t gen1_as_table_seen_gen;

   /* Transient per-submit cache valid only during hk_queue_submit() under
    * vk_queue_lock(): avoids repeating drmSyncobjQuery() across lazy-twin,
    * host-qreset, and submit-body wait checks for the same submit wait list. */
   bool waits_known_internal_active;
   bool waits_classified_active;
   struct hk_cover_shadow *cover_pending;
   const struct vk_queue_submit *cover_submit;
   /* Only the unsplit effective submission covers all original recordings. */
   const struct vk_queue_submit *retire_submit;
   struct hk_cover_wait_points cover_wait_points;
   bool cover_inputs_ready; /* No pending host or external dependencies. */
   bool clear_bindings_ready; /* No late sparse bind can precede the clears. */
   /* AGX2: unresolved host/external wait with may_alias_memory; force full
    * CDM barrier words on any submit-time fused AGX2 dispatch too. */
   bool force_full_agx2_barriers;
   /* Sparse bind inputs (and any pending earlier-batch sparse waits) were
    * already waited to completion before re-acquiring the backing queue lock
    * in hk_queue_submit(). When sparse_bound_done is also true, the VM_BIND
    * batch and sparse residency metadata updates already completed outside the
    * shared backing-queue lock as well, and sparse_bound_sstt_updated carries
    * whether an SSTT flush is required. */
   bool sparse_inputs_waited;
   bool sparse_bound_done;
   bool sparse_bound_sstt_updated;
   uint32_t waits_known_internal_wait_count;
   const struct vk_sync_wait *waits_known_internal_waits;
   uint64_t waits_internal_mask;

   /* Scratch for queue_submit: the resolved sync fields of each stream
    * occurrence of the submission being built (hk_sync_resolve_submit()). */
   struct util_dynarray sync_resolved;
   /* CDM ordinal and dependency map for host query copy removal. */
   struct util_dynarray qcopy_remap;
   /* Scratch for submit-time bare CDM timestamp carrier coalescing/absorption. */
   struct util_dynarray absorb_mask;
   struct util_dynarray absorb_ts;
   /* Scratch for submit-time producer-EOT dual-store copy fusion. */
   struct util_dynarray fused_vdm_mask;
   struct util_dynarray fused_prod_mask;
   struct util_dynarray fused_skip_mask;
   struct util_dynarray fused_vdm_remap;
   /* Scratch for submit-time dead zero-draw clear VDM stripping. */
   struct util_dynarray dead_clear_vdm_mask;
   struct util_dynarray dead_clear_pet_mask;
   struct util_dynarray dead_clear_skip_mask;
   struct util_dynarray dead_clear_vdm_remap;
   /* Scratch for submit-time Gen17+ render-store drain cut indices. */
   struct util_dynarray render_store_drain_cuts;

   /* Rollback log for queue->sync before the submission being built, restored
    * when the kernel refuses it without taking any of it
    * (hk_drm_submit_refusal()). */
   struct hk_sync_queue_undo sync_undo;
   /* Reusable command payload buffer for DRM_IOCTL_ASAHI_SUBMIT. */
   struct util_dynarray submit_payload;

   /* Reusable scratch for submit packing (hk_pack_runs()). */
   struct {
      struct util_dynarray members;
      struct util_dynarray runs;
      struct util_dynarray commands;
      struct util_dynarray out_map;
      /* Per member: the fused compute-pair plan and its elision state. */
      struct util_dynarray fused;
      struct util_dynarray plans;
      struct util_dynarray planned_suppressed;
      struct util_dynarray suppressed_arr;
      struct util_dynarray run_sup;
      /* Buffers the packets read until they complete: their streams, the
       * fused shaders' code, uniform loaders and root tables. */
      struct util_dynarray extra_bos;
      struct hk_packed_submit *packets;
      unsigned packets_cap;
      /* Observed completion durations for repeated multi-CB looping
       * submissions, used to budget packets safely below firmware timeouts. */
      struct hk_pack_obs_entry obs[HK_PACK_OBS_SLOTS];
      uint32_t obs_pending;
      uint64_t obs_epoch;
      uint64_t obs_tick;
   } pack;

   /* Per-queue LRU cache of immutable packed compute submissions. */
   struct hk_pack_cache *pack_cache;

   /* Reusable scratch and packets for submit-time render packing
    * (hk_render_pack_runs()). */
   struct {
      struct util_dynarray commands;
      struct util_dynarray runs;
      struct util_dynarray targets;
      struct util_dynarray slice_cs;
      struct util_dynarray aux_cs;
      struct util_dynarray table_rebases;
      struct hk_render_packet *packets;
      unsigned packets_cap;
      struct hk_cmd_buffer *slices;
      unsigned slices_cap;
      struct agx_bo *pre_bo;
      struct agx_bo *table_bo;
   } rpack;

   /* Reusable scratch for submit-time deferred leading timestamp detachment
    * (hk_lead_ts_detach_submit()). */
   struct {
      struct util_dynarray commands;
      struct util_dynarray cs_buf;
      struct hk_cmd_buffer *wrappers;
      unsigned wrappers_cap;
   } lead_ts_detach;

   /* Scratch buffers for submit-time materialization of host-aliased
    * timestamps that conflict with a later GPU-kept command in the same
    * submission. Reused across submits and freed in hk_queue_finish(). */
   struct {
      struct util_dynarray commands;
      struct util_dynarray cbs;
      struct util_dynarray cs_buf;
      struct util_dynarray pass_recs;
      /* Aliases left to the host worker, struct hk_host_ts_alias_op. */
      struct util_dynarray host_ops;
      /* Redirect table entries to set, struct hk_ts_alias_patch. */
      struct util_dynarray patches;
   } ts_mat;

   /* Compute kick (hk_compute_kick.c). watched is set at device creation
    * for a queue whose priority class has a kick queue. The rest is
    * protected by the kicker's lock. */
   struct {
      bool watched;

      /* Timeline point of the last submission with compute work, 0 once
       * the kicker has seen it complete. */
      uint64_t pending;

      /* Active packed global-atomic submissions guarded against concurrent
       * kick-queue activation (protected by the kicker's lock). */
      unsigned packed_atomics_inflight;
      uint64_t packed_atomics_point;

      /* Kicker thread only: the queue timeline value last seen, and when
       * the next kick is due if it stays there (0: not yet seen). */
      uint64_t seen;
      int64_t due_ns;
   } kick;
   /* G17P sibling kernel queues (N = HK_G17P_SIBLING_QUEUES on G17P,
    * otherwise 1, which is off; see hk_queue.c). Submissions that depend on no earlier submission and hold only plain
    * compute streams take turns over N kernel queues, the primary (drm.id)
    * and N - 1 siblings, so consecutive ones may run side by side. Every
    * kernel queue signals the same timeline (drm.syncobj), whose points
    * complete in order, so fences, semaphores and the queue's completed
    * point keep covering all earlier work. Command ordinals are per kernel
    * queue; sync.submitted keeps counting every command of the queue.
    */
   struct {
      /* Kernel queues in the rotation, the primary included; 1 is off. */
      uint32_t count;
      /* Next kernel queue in the rotation. */
      uint32_t next;
      /* Sibling kernel queue IDs ([0] unused), UINT32_MAX until first use. */
      uint32_t id[HK_QUEUE_SIBLINGS_MAX];
      /* Whether each sibling kernel queue accepted ASYNC_SUBMIT. */
      bool async_submit[HK_QUEUE_SIBLINGS_MAX];
      /* Commands submitted to each kernel queue, per subqueue. */
      uint64_t submitted[HK_QUEUE_SIBLINGS_MAX][HK_SYNC_NUM_SQ];
      /* A sibling has run work since the primary kernel queue started, so
       * its ordinals no longer equal sync.submitted. */
      bool used;
      /* Timeline point of the latest submission to a sibling. */
      uint64_t last_point;
      /* Timeline point of the latest packed submission containing global
       * atomics; sibling routing stays off until it completes. */
      uint64_t packed_atomic_point;
   } sib;

   /* Per-queue lazy command pool + reusable helper CB slots for cross-CB
    * Gen9 storage-RT decompression prepends. */
   struct hk_g17p_storage_queue_state g17p_storage;

   /* Device-owned host_seq slot and opaque (generation, slot) handle. */
   struct hk_host_seq_slot *host_seq_slot;
   const void *host_seq_src;

   /* True for VK_QUEUE_VIDEO_ENCODE_BIT_KHR queues backed by V4L2 M2M. */
   bool is_video_encode;
   uint32_t video_inflight;
};

/* A timestamp carrier already waits for the entire prior command prefix.
 * Only an SSTT flush prepends a command that does not name that prefix. */
static inline bool
hk_queue_submit_can_lower_gpu_waits(bool exact_ordinals, bool allow_gpu_waits,
                                    bool replaced, bool flush_sstt)
{
   return exact_ordinals && allow_gpu_waits && !replaced && !flush_sstt;
}

static inline struct hk_device *
hk_queue_device(struct hk_queue *queue)
{
   return (struct hk_device *)queue->vk.base.device;
}

static inline void
hk_queue_note_signalled_at(struct hk_queue *queue, uint64_t point,
                           uint64_t now_ns)
{
   uint64_t seen = p_atomic_read(&queue->drm.signalled_value);
   if (seen >= point)
      return;

   uint64_t seen_ns = p_atomic_read(&queue->drm.signalled_ns);
   while (seen_ns < now_ns) {
      const uint64_t prev =
         p_atomic_cmpxchg(&queue->drm.signalled_ns, seen_ns, now_ns);
      if (prev == seen_ns)
         break;
      seen_ns = prev;
   }

   uint64_t seen_pt = p_atomic_read(&queue->drm.signalled_ns_point);
   while (seen_pt < point) {
      const uint64_t prev =
         p_atomic_cmpxchg(&queue->drm.signalled_ns_point, seen_pt, point);
      if (prev == seen_pt)
         break;
      seen_pt = prev;
   }

   while (seen < point) {
      const uint64_t prev =
         p_atomic_cmpxchg(&queue->drm.signalled_value, seen, point);
      if (prev == seen)
         break;
      seen = prev;
   }

   struct hk_host_seq_slot *slot = queue->host_seq_slot;
   if (slot != NULL) {
      uint64_t sseen = __atomic_load_n(&slot->signalled_value, __ATOMIC_RELAXED);
      while (sseen < point) {
         if (__atomic_compare_exchange_n(&slot->signalled_value, &sseen, point,
                                         false, __ATOMIC_RELEASE,
                                         __ATOMIC_RELAXED))
            break;
      }
   }
}

void hk_queue_set_drm_id(struct hk_queue *queue, uint32_t id);

static inline void
hk_queue_set_sib_used(struct hk_queue *queue, bool used)
{
   p_atomic_set(&queue->sib.used, used);
   if (queue->host_seq_slot != NULL)
      __atomic_store_n(&queue->host_seq_slot->sib_used, used, __ATOMIC_RELEASE);
}

static inline void
hk_queue_note_signalled(struct hk_queue *queue, uint64_t point)
{
   if (p_atomic_read(&queue->drm.signalled_value) >= point)
      return;
   hk_queue_note_signalled_at(queue, point, (uint64_t)os_time_get_nano());
}


/* Whether a queue publishes API signals from its cumulative queue timeline
 * because independent engines or sibling kernel queues may finish out of
 * order. */
static inline bool
hk_queue_uses_cumulative_signals(const struct agx_device *dev)
{
   return agx_chip_submission_model(dev->chip) == AGX_SUBMISSION_MODEL_DUAL ||
          (dev->params.features & DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES) != 0;
}

/* Whether a non-chunked submission with output signals can publish them
 * atomically inside DRM_IOCTL_ASAHI_SUBMIT via cumulative signals. */
static inline bool
hk_queue_kernel_cumulative_supported(const struct agx_device *dev,
                                     bool cumulative_signals,
                                     bool chunk_timelines,
                                     unsigned signal_count)
{
   return cumulative_signals && !chunk_timelines && signal_count > 0 &&
          (dev->params.features & DRM_ASAHI_FEATURE_CUMULATIVE_SIGNALS) != 0;
}

/* gpu_waits_token is what hk_gpu_waits_begin_submit() returned before the
 * submit ioctl on the direct path; with forward it is unused. */
static inline VkResult
hk_queue_finish_submit_signals_ext(
   struct hk_device *dev, struct hk_queue *queue, struct vk_queue_submit *submit,
   uint64_t gpu_waits_token, VkResult result, unsigned ordered,
   uint64_t queue_point,
   VkResult (*forward)(struct hk_device *, struct hk_queue *,
                       struct vk_queue_submit *),
   struct hk_gpu_wait_ext_source ext)
{
   /* With fallback transfers, this is where the payload becomes visible.
    * The direct path began before the submit ioctl. */
   if (forward) {
      gpu_waits_token = 0;
      if (result == VK_SUCCESS)
         gpu_waits_token = hk_gpu_waits_begin_submit(dev, submit->signal_count,
                                                     submit->signals);
      else
         hk_gpu_waits_forget_submit_signals(dev, submit->signal_count,
                                           submit->signals);
      const VkResult signal_result = forward(dev, queue, submit);
      if (result == VK_SUCCESS)
         result = signal_result;
   }

   hk_gpu_waits_end_submit_ext(dev, queue, gpu_waits_token,
                               submit->signal_count, submit->signals, result,
                               ordered, queue_point, ext);
   return result;
}

static inline VkResult
hk_queue_finish_submit_signals(
   struct hk_device *dev, struct hk_queue *queue, struct vk_queue_submit *submit,
   uint64_t gpu_waits_token, VkResult result, unsigned ordered,
   uint64_t queue_point,
   VkResult (*forward)(struct hk_device *, struct hk_queue *,
                       struct vk_queue_submit *))
{
   return hk_queue_finish_submit_signals_ext(
      dev, queue, submit, gpu_waits_token, result, ordered, queue_point,
      forward, (struct hk_gpu_wait_ext_source){0});
}

/* Give the scheduler a cost class only for a single known grid. A
 * 64K-thread arithmetic sweep put the crossover between 256 and 384
 * iterations (about 48M and 72M thread instructions). Leave a band
 * below 64M to measured history. Avoid an overflowing work product. */
static inline uint32_t
hk_placement_cost(uint64_t threads, unsigned dispatches, bool indirect,
                  uint16_t ops)
{
   if (!threads || threads == UINT64_MAX || dispatches != 1 || indirect || !ops)
      return 0;

   const uint64_t heavy = UINT64_C(1) << 26;
   if (threads >= heavy || threads * ops >= heavy)
      return AGX_PLACEMENT_HEAVY;
   if (threads * ops <= heavy / 2)
      return AGX_PLACEMENT_LIGHT;
   return 0;
}

/* Whether a G18G (AGX3D) CDM stream should avoid concurrent multi-channel
 * fan-out on single-cluster hardware: any stream containing a single dispatch
 * with >= 32K threads (> 3x G18G's single-cluster resident thread capacity,
 * e.g. tiled_lighting, volumetric_fog, deferred_light) already saturates the
 * cluster, and fanning out 3 concurrent submits across firmware channels at
 * depth>=3 causes ~3x throughput collapse on shared-memory/cache-heavy shaders
 * (tiled_lighting: 6,757 -> 2,212 us; volumetric_fog: 1,174 -> 375 us) while
 * single-dispatch ALU shaders (deferred_light: 6,579 us) stay 1.00x. Streams
 * of only small under-occupied dispatches (< 32K threads each, e.g.
 * small_dispatches) keep multi-channel overlap even when many small dispatches
 * sum to >= 64K total threads. */
static inline bool
hk_g18_cdm_avoid_multi_channel(const struct agx_device *dev,
                               uint64_t max_dispatch_threads)
{
   return agx_chip_is_agx3d(dev->chip) && max_dispatch_threads >= 32768u;
}

/* Whether a VkQueue should open sibling compute kernel queues to overlap
 * independent compute kicks within the same context. Not where the kernel
 * already spreads each queue's independent compute over several firmware
 * queues (DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL): both would fan out.
 * Also disabled on G18G (AGX3D): single-cluster G18G hardware already
 * achieves sub-microsecond sequential kick gaps on one queue, while
 * round-robining multi-dispatch flags=5 streams across 3 sibling kernel
 * queues causes ~3x throughput collapse at depth=4 from concurrent cache
 * flush/drain contention (and disables progress-anchor fast paths). */
static inline bool
hk_queue_sibling_compute_supported(const struct agx_device *dev,
                                   bool exact_prior)
{
   const uint64_t required = DRM_ASAHI_FEATURE_CUMULATIVE_SIGNALS |
                             DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS;
   return !dev->is_virtio && !(dev->debug & AGX_DBG_1QUEUE) && exact_prior &&
          !agx_chip_is_agx3d(dev->chip) &&
          hk_queue_uses_cumulative_signals(dev) &&
          (dev->params.features & required) == required &&
          !(dev->params.features & DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL);
}

/* Whether a device/queue may execute pure host-mapped TIMESTAMP
 * vkCmdCopyQueryPoolResults streams asynchronously on a per-queue host-CPU
 * worker thread instead of stalling the GPU compute queue. */
static inline bool
hk_queue_host_qcopy_supported(const struct agx_device *dev)
{
   return !dev->is_virtio && !(dev->debug & AGX_DBG_SYNC) &&
          agx_chip_is_admitted(dev->chip);
}

/* Whether a device may elide pure VK_QUERY_TYPE_TIMESTAMP vkCmdResetQueryPool
 * command buffers and control streams on the host (enabled on
 * NO_QUERY_ACCESS devices). */
static inline bool
hk_queue_host_qreset_supported(const struct agx_device *dev)
{
   return !dev->is_virtio && !(dev->debug & AGX_DBG_TRACE) &&
          (dev->params.features & DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS) != 0;
}

/* Whether a compute command without a launch must describe its resources too
 * (hk_queue_no_launch_g18_resources). On drm/asahi a smaller pool retained
 * after a resource-described launch can reject a command without them. The
 * Aurora ring handles packets without resources independently. */
static inline bool
hk_queue_g18_describes_no_launch(const struct agx_device *dev)
{
   return agx_g18_compute_resources(dev) && !dev->aurora_v2;
}

/* The fixed timestamp packet has no resource suffix. Keep this check out of
 * stamp ordering and host visibility decisions. */
static inline bool
hk_queue_ts_carrier_allowed(const struct agx_device *dev)
{
   return hk_ts_carrier_supported(dev->chip) &&
          !hk_queue_g18_describes_no_launch(dev);
}

/* Whether a device may pack aliased end-timestamps onto a producing stream and
 * fall back to queue->ts_carrier_bo carriers when host qcopy cannot satisfy a
 * consumer. */
static inline bool
hk_queue_ts_alias_pack_supported(const struct agx_device *dev,
                                 bool host_qcopy_enabled)
{
   return host_qcopy_enabled && hk_queue_ts_carrier_allowed(dev) &&
          (dev->params.features & DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS) != 0;
}

struct hk_host_qcopy_op;
struct hk_host_ts_alias_op;
struct hk_ts_query_reset;

void hk_host_qcopy_execute_ops(struct hk_device *dev,
                               const struct hk_host_qcopy_op *ops,
                               unsigned op_count, const int32_t *stop_flag);
void hk_host_ts_alias_execute(const struct hk_host_ts_alias_op *ops,
                              unsigned op_count);
void hk_host_qcopy_wait_conflicts(struct hk_device *dev,
                                  struct hk_queue *self_queue,
                                  struct hk_cmd_buffer *const *cmds,
                                  unsigned count, const bool *self_strip_mask,
                                  unsigned stream_count);
enum hk_host_qcopy_fb_reason {
   HK_HOST_QCOPY_FB_NONE     = 0,
   HK_HOST_QCOPY_FB_SAME_WAR = 1,
   HK_HOST_QCOPY_FB_SAME_WAW = 2,
};

unsigned hk_host_qcopy_select_streams_ex(struct hk_cmd_buffer *const *cmds,
                                         unsigned count,
                                         uint32_t current_alias_gen,
                                         bool *strip_mask,
                                         uint8_t *fb_reasons,
                                         unsigned stream_count,
                                         unsigned *op_count_out);
unsigned hk_host_qcopy_select_streams(struct hk_cmd_buffer *const *cmds,
                                      unsigned count,
                                      uint32_t current_alias_gen,
                                      bool *strip_mask,
                                      unsigned stream_count,
                                      unsigned *op_count_out);
enum hk_host_qcopy_conflict_bits {
   HK_HOST_QCOPY_CONFLICT_WAR_TS            = 1u << 0,
   HK_HOST_QCOPY_CONFLICT_WAR_QA            = 1u << 1,
   HK_HOST_QCOPY_CONFLICT_WAW_DST_UNTRACKED = 1u << 2,
   HK_HOST_QCOPY_CONFLICT_WAW_DST_RANGE     = 1u << 3,
   HK_HOST_QCOPY_CONFLICT_WAW_DST_IMM       = 1u << 4,
   HK_HOST_QCOPY_CONFLICT_WAW_DST =
      HK_HOST_QCOPY_CONFLICT_WAW_DST_UNTRACKED |
      HK_HOST_QCOPY_CONFLICT_WAW_DST_RANGE |
      HK_HOST_QCOPY_CONFLICT_WAW_DST_IMM,
   HK_HOST_QCOPY_CONFLICT_ALIAS             = 1u << 5,
   HK_HOST_QCOPY_CONFLICT_EVENTS            = 1u << 6,
   HK_HOST_QCOPY_CONFLICT_BDA               = 1u << 7,
};

uint32_t hk_host_qcopy_ops_conflict_mask(const struct hk_host_qcopy_op *ops,
                                         unsigned op_count,
                                         uint32_t job_alias_gen,
                                         uint32_t current_alias_gen,
                                         struct hk_cmd_buffer *const *cmds,
                                         unsigned count,
                                         const bool *skip_mask,
                                         unsigned skip_count);
bool hk_host_qcopy_ops_conflict(const struct hk_host_qcopy_op *ops,
                                unsigned op_count, uint32_t job_alias_gen,
                                uint32_t current_alias_gen,
                                struct hk_cmd_buffer *const *cmds,
                                unsigned count);
void hk_host_qcopy_worker_init(struct hk_device *dev, struct hk_queue *queue);
void hk_host_qcopy_worker_finish(struct hk_device *dev, struct hk_queue *queue);
void hk_host_qcopy_worker_wait_idle(struct hk_device *dev,
                                    struct hk_queue *queue);
void hk_device_wait_host_qcopy_idle(struct hk_device *dev);
void hk_device_wait_host_qcopy_range(struct hk_device *dev,
                                     uint32_t pool_handle, uint64_t start_B,
                                     uint64_t end_B);
void hk_device_flush_ready_host_ts_aliases(struct hk_device *dev,
                                           uint32_t pool_handle,
                                           uint64_t start_B, uint64_t end_B);
void hk_device_flush_ready_host_qcopies(struct hk_device *dev);
void hk_device_wait_host_qcopy_clock(struct hk_device *dev,
                                     const struct hk_qcopy_clock *clock);
void hk_device_wait_host_qcopy_dst_bo(struct hk_device *dev,
                                      const struct agx_bo *bo);
bool hk_device_host_qcopy_overlaps_resets(
   struct hk_device *dev, const struct hk_ts_query_reset *resets,
   unsigned reset_count);
VkResult hk_host_qcopy_wait_pending_inputs(
   struct hk_device *dev, const struct vk_queue_submit *submit);
VkResult hk_host_qcopy_enqueue_direct(
   struct hk_device *dev, struct hk_queue *queue, uint64_t wait_point,
   uint64_t empty_wait_point, const struct hk_host_qcopy_op *ops,
   unsigned op_count, uint32_t alias_gen, uint32_t signal_count,
   const struct vk_sync_signal *signals);
VkResult hk_host_qcopy_enqueue_ts_alias_direct(
   struct hk_device *dev, struct hk_queue *queue, uint64_t wait_point,
   uint64_t empty_wait_point, const struct hk_host_ts_alias_op *ops,
   unsigned op_count, uint32_t signal_count,
   const struct vk_sync_signal *signals);

VkResult hk_queue_init(struct hk_device *dev,
                       const VkDeviceQueueCreateInfo *pCreateInfo,
                       uint32_t index_in_family);

VkResult hk_queue_init_kick(struct hk_device *dev,
                           enum drm_asahi_priority priority,
                           struct hk_queue **out);

void hk_queue_finish(struct hk_device *dev, struct hk_queue *queue);

void hk_device_quiesce_lost_submissions(struct hk_device *dev);
void hk_device_quiesce_sync_submissions(struct hk_device *dev,
                                        const struct vk_sync *permanent,
                                        const struct vk_sync *temporary);
void hk_device_quiesce_cmd_pool_submissions(struct hk_device *dev,
                                            const struct vk_command_pool *pool);
void hk_device_quiesce_cmd_buffer_submissions(
   struct hk_device *dev, const struct vk_command_buffer *cmd);
void hk_device_quiesce_buffer_submissions(struct hk_device *dev,
                                          VkBuffer buffer);
void hk_device_quiesce_image_submissions(struct hk_device *dev, VkImage image);
void hk_device_quiesce_memory_submissions(struct hk_device *dev,
                                          VkDeviceMemory memory);
void hk_queue_host_seq_init(struct hk_device *dev, struct hk_queue *queue);
void hk_queue_host_seq_finish(struct hk_device *dev, struct hk_queue *queue);
enum vk_host_seq_status hk_queue_host_seq_status(struct vk_device *vk_dev,
                                                 const void *src, uint32_t seq);
bool hk_queue_host_seq_passed(struct vk_device *vk_dev, const void *src,
                              uint32_t seq);
void hk_device_wait_submitted(struct hk_device *dev, uint64_t timeout_ns);

/* The first command buffer of the submission whose recording failed, or NULL.
 * Such a command buffer is not executable (vkEndCommandBuffer returned its
 * error) and its streams may be incomplete. */
struct vk_command_buffer *
hk_submit_first_errored_cmd_buffer(const struct vk_queue_submit *submit);

uint32_t hk_submit_aggregate_flags(const struct vk_queue_submit *submit,
                                   struct vk_command_buffer **errored_out);

uint32_t hk_effective_submit_flags(bool storage_wrapped,
                                   const struct vk_queue_submit *effective_submit,
                                   uint32_t orig_submit_flags);

void hk_submit_mark_skipped_timeline_waits(const struct vk_sync_wait *waits,
                                           uint32_t wait_count,
                                           bool *skip_out);

VkResult hk_queue_submit_bind_sparse_memory(struct hk_device *device,
                                            struct vk_queue_submit *submission);

VkResult hk_queue_wait_sparse_bind_inputs_for_submit(
   struct hk_device *device, struct hk_queue *queue,
   struct vk_queue_submit *submission);

VkResult hk_queue_bind_sparse_for_submit(
   struct hk_device *device, struct hk_queue *queue,
   struct vk_queue_submit *submission, bool *inputs_waited_out,
   bool *bound_out, bool *sstt_updated_out);

VkResult hk_queue_wait_sparse_bind_inputs(struct vk_queue *vk_queue,
                                          uint64_t abs_timeout_ns);

VkResult hk_queue_try_host_reset_submit(struct hk_device *dev,
                                        struct hk_queue *queue,
                                        struct vk_queue_submit *submit,
                                        unsigned *elided_prefix,
                                        bool *untouched);

unsigned hk_host_qreset_select_streams(struct hk_cmd_buffer *const *cmds,
                                       unsigned count, bool *strip_mask,
                                       unsigned stream_count,
                                       unsigned *reset_count_out,
                                       unsigned *same_submit_fb_out);

struct hk_queue_done_cache;
bool hk_queue_query_progress(struct hk_device *dev, struct hk_queue *queue,
                             uint64_t target, struct hk_queue_done_cache *cache,
                             uint64_t *done_out);

bool hk_queue_timeline_point_retired(struct hk_device *dev,
                                     struct hk_queue *queue, uint64_t point);

bool hk_queue_has_pending_external_wait(struct hk_device *dev,
                                        struct hk_queue *queue);
bool hk_queue_has_pending_host_wait(struct hk_device *dev,
                                    struct hk_queue *queue);
bool hk_device_has_pending_external_wait(struct hk_device *dev,
                                         struct hk_queue *queue);
bool hk_submit_has_external_wait(struct hk_device *dev,
                                 const struct vk_queue_submit *submit);
bool hk_submit_forces_full_lazy_twins(struct hk_device *dev,
                                      struct hk_queue *queue,
                                      const struct vk_queue_submit *submit,
                                      bool *submit_has_host_wait_out,
                                      bool *submit_has_external_wait_out);
bool hk_queue_has_pending_external_wait_for_qreset(struct hk_device *dev,
                                                   struct hk_queue *queue);
bool hk_queue_has_pending_external_wait_for_pure_gpu(struct hk_device *dev,
                                                     struct hk_queue *queue);
bool hk_queue_track_external_waits(struct hk_device *dev,
                                   struct hk_queue *queue,
                                   const struct vk_queue_submit *submit,
                                   uint64_t *ext_wait_new_point_out);
void hk_queue_note_external_wait_submit(struct hk_queue *queue,
                                        bool ext_wait_tracked,
                                        uint64_t ext_wait_new_point);

uint32_t hk_queue_independent_budget(struct hk_device *dev);

bool hk_pack_atomics_allowed(struct hk_device *dev, struct hk_queue *queue);

enum drm_asahi_priority hk_queue_resolve_drm_priority(
   enum agx_chip chip, const VkDeviceQueueCreateInfo *pCreateInfo,
   uint32_t index_in_family);

void hk_queue_share(struct hk_device *dev, struct hk_queue *queue);

VkResult hk_queue_ensure_ts_carrier(struct hk_device *dev,
                                    struct hk_queue *queue);
bool hk_render_pack_overflow_stamps_ok(const struct hk_device *dev);

#define HK_QUEUE_PACK_PACKETS_MAX_RETAIN    4u
#define HK_QUEUE_RPACK_PACKETS_MAX_RETAIN   4u
#define HK_QUEUE_RPACK_SLICES_MAX_RETAIN    4u
#define HK_QUEUE_TS_MAT_CBS_MAX_RETAIN      2u
#define HK_QUEUE_LEAD_TS_WRAPPERS_MAX_RETAIN 2u
#define HK_QUEUE_CS_SCRATCH_MAX_RETAIN      (256u * 1024u)
#define HK_QUEUE_SYNC_SCRATCH_MAX_RETAIN    (64u * 1024u)

void hk_queue_rpack_free_packets(struct hk_queue *queue);
void hk_queue_lead_ts_detach_free(struct hk_queue *queue);
void hk_queue_trim_scratch(struct hk_queue *queue);

bool hk_render_pack_runs(struct hk_device *dev, struct hk_queue *queue,
                         const struct vk_queue_submit *submit,
                         struct vk_queue_submit *effective);

bool hk_lead_ts_detach_submit(struct hk_device *dev, struct hk_queue *queue,
                              const struct vk_queue_submit *submit,
                              struct vk_queue_submit *effective);

struct hk_ts_alias_patch {
   uint64_t *entry;
   uint64_t addr;
};

bool hk_queue_route_ts_aliases(struct hk_queue *queue,
                               struct hk_cs *const *streams,
                               unsigned stream_count, const bool *strip_mask,
                               bool host_ok, bool *mat_mask,
                               unsigned *copy_count);

/* Submit-time selection of standalone/coalesced zero-draw clear VDM streams
 * whose stored attachment planes are wholly overwritten by later render passes
 * in the same submission before any non-attachment exposure or read. Marks
 * stripped producers in dead_clear_vdm_mask[] and consumers needing
 * PROCESS_EMPTY_TILES | SPLIT_EMPTY_TILES in dead_clear_pet_mask[]. */
unsigned hk_queue_select_dead_clear_vdms(
   struct hk_device *dev, const struct vk_queue_submit *submit,
   const struct hk_cs *uts_cs, bool clear_bindings_ready,
   unsigned stripped_total, const bool *combined_strip_mask,
   unsigned fused_vdm_stripped, const bool *fused_prod_mask,
   const bool *fused_vdm_mask, unsigned stream_count,
   bool *dead_clear_vdm_mask, bool *dead_clear_pet_mask);

VkResult hk_queue_materialize_ts_aliases(
   struct hk_device *dev, struct hk_queue *queue,
   const struct vk_queue_submit *src_submit, struct vk_queue_submit *dst_submit,
   const bool *mat_mask, unsigned old_stream_count, bool **strip_mask_io,
   bool **strip_mask_heap_io, uint8_t **fb_reasons_io, unsigned stripped_qcopy,
   uint64_t recorded_sq_count[HK_SYNC_NUM_SQ],
   uint32_t sq_count[HK_SYNC_NUM_SQ], unsigned *stream_count_io,
   size_t *est_payload_bytes_io, struct hk_cs **uts_cs_io, size_t cdm_est_bytes);
