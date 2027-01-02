/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Production geometry-heap ring slot allocator, queue-topology gating, and
 * command-buffer lifetime regression tests (no DRM device required).
 */
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_bo.h"
#include "aurora/lib/agx_device.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "poly/geometry.h"
#include "util/u_atomic.h"
#include "vk_alloc.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

#define IQ DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES
#define MEDIUM (DRM_ASAHI_PRIORITY_MEDIUM + 1)
#define HIGH   (DRM_ASAHI_PRIORITY_HIGH + 1)
#define HOST_AS_QUEUE_INDEX 0xffffu
#define ONE_SECOND_NS INT64_C(1000000000)

struct fake_heap_bo {
   struct agx_bo bo;
   struct agx_va va;
   _Alignas(HK_HEAP_DESC_STRIDE_B) uint8_t map_storage[2048];
};

static struct fake_heap_bo fake_bos[256];
static uint32_t fake_bo_next;
static uint32_t fake_bo_create_calls;
static uint32_t fake_bo_unref_calls;
static int fail_create_on_call; /* 1-based call index to fail, or -1 for all */
static bool fake_bo_oversize;   /* BOs twice the request, as the BO cache may */
static int64_t now_ns;

struct fake_syncobj_state {
   uint32_t handle;
   uint64_t completed;
   int err;
};

static struct fake_syncobj_state fake_syncobjs[32];
static unsigned fake_syncobj_count;
static uint32_t fake_syncobj_query_calls;

struct flush_rec {
   const void *start;
   size_t size;
};

static struct flush_rec flush_recs[32];
static uint32_t flush_rec_count;

struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, size_t size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);
VkResult __wrap___vk_errorf(const void *object, VkResult error,
                            const char *file, int line, const char *format, ...);
void __wrap___vk_log_impl(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                          VkDebugUtilsMessageTypeFlagsEXT types,
                          int object_count, const void **objects,
                          const char *file, int line, const char *format, ...);
VkResult __wrap__vk_device_set_lost(struct vk_device *device, const char *file,
                                    int line, const char *msg, ...);
int64_t __wrap_os_time_get_nano(void);
void __wrap_util_flush_inval_range(void *start, size_t size);
int __wrap_drmSyncobjQuery(int fd, uint32_t *handles, uint64_t *points,
                           uint32_t handle_count);

int
__wrap_drmSyncobjQuery(int fd, uint32_t *handles, uint64_t *points,
                       uint32_t handle_count)
{
   (void)fd;
   p_atomic_inc(&fake_syncobj_query_calls);
   for (uint32_t i = 0; i < handle_count; ++i) {
      bool found = false;
      for (unsigned j = 0; j < fake_syncobj_count; ++j) {
         if (fake_syncobjs[j].handle == handles[i]) {
            if (fake_syncobjs[j].err)
               return fake_syncobjs[j].err;
            points[i] = fake_syncobjs[j].completed;
            found = true;
            break;
         }
      }
      if (!found)
         return -1;
   }
   return 0;
}

static void
fake_syncobj_set(uint32_t handle, uint64_t completed, int err)
{
   for (unsigned i = 0; i < fake_syncobj_count; ++i) {
      if (fake_syncobjs[i].handle == handle) {
         fake_syncobjs[i].completed = completed;
         fake_syncobjs[i].err = err;
         return;
      }
   }
   CHECK(fake_syncobj_count < ARRAY_SIZE(fake_syncobjs));
   fake_syncobjs[fake_syncobj_count++] = (struct fake_syncobj_state){
      .handle = handle,
      .completed = completed,
      .err = err,
   };
}

void
__wrap_util_flush_inval_range(void *start, size_t size)
{
   uint32_t idx = p_atomic_fetch_add(&flush_rec_count, 1);
   if (idx < ARRAY_SIZE(flush_recs)) {
      flush_recs[idx].start = start;
      flush_recs[idx].size = size;
   }
}

static void
reset_flush_recs(void)
{
   p_atomic_set(&flush_rec_count, 0);
   memset(flush_recs, 0, sizeof(flush_recs));
}

static bool
flushed_exact(const void *start, size_t size)
{
   uint32_t count = p_atomic_read(&flush_rec_count);
   for (uint32_t i = 0; i < count && i < ARRAY_SIZE(flush_recs); ++i) {
      if (flush_recs[i].start == start && flush_recs[i].size == size)
         return true;
   }
   return false;
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   uint32_t call = p_atomic_inc_return(&fake_bo_create_calls);
   if (fail_create_on_call < 0 || (int)call == fail_create_on_call)
      return NULL;

   uint32_t idx = p_atomic_fetch_add(&fake_bo_next, 1);
   CHECK(idx < ARRAY_SIZE(fake_bos));

   struct fake_heap_bo *slot = &fake_bos[idx];
   memset(slot, 0, sizeof(*slot));
   slot->va.addr = UINT64_C(0x100000000) + ((uint64_t)idx + 1u) * size;
   slot->va.size_B = size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = fake_bo_oversize ? 2 * size : size;
   slot->bo.flags = flags;
   if (size <= sizeof(slot->map_storage)) {
      slot->bo.flags |= AGX_BO_HOST_PTR;
      slot->bo._map = slot->map_storage;
   }
   p_atomic_set(&slot->bo.refcnt, 1);
   return &slot->bo;
}

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   if (!bo)
      return;
   p_atomic_inc(&fake_bo_unref_calls);
   p_atomic_dec(&bo->refcnt);
}

VkResult
__wrap___vk_errorf(const void *object, VkResult error, const char *file,
                   int line, const char *format, ...)
{
   return error;
}

/* What debug messengers get */
static char last_message[512];
static unsigned messages;

void
__wrap___vk_log_impl(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                     VkDebugUtilsMessageTypeFlagsEXT types, int object_count,
                     const void **objects, const char *file, int line,
                     const char *format, ...)
{
   CHECK(severity == VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT);
   CHECK(object_count == 1 && objects[0]);

   /* The application's messenger may wait for a thread that takes this lock. */
   const struct hk_device *dev =
      container_of(objects[0], struct hk_device, vk.base);
   CHECK(dev->heap_lock.val == 0);

   va_list args;
   va_start(args, format);
   vsnprintf(last_message, sizeof(last_message), format, args);
   va_end(args);
   messages++;
}

static unsigned lost_calls;

VkResult
__wrap__vk_device_set_lost(struct vk_device *device, const char *file, int line,
                           const char *msg, ...)
{
   lost_calls++;
   return VK_ERROR_DEVICE_LOST;
}

/* Whether there is one new message, with this text in it */
static bool
one_message(const char *text)
{
   const bool ok = messages == 1 && strstr(last_message, text);
   if (!ok)
      fprintf(stderr, "%u messages, last: %s\n", messages, last_message);
   messages = 0;
   return ok;
}

static void
reset_fake_bos(void)
{
   fake_bo_next = 0;
   fake_bo_create_calls = 0;
   fake_bo_unref_calls = 0;
   fail_create_on_call = 0;
   now_ns = ONE_SECOND_NS;
   fake_syncobj_count = 0;
   fake_syncobj_query_calls = 0;
   memset(fake_syncobjs, 0, sizeof(fake_syncobjs));
}

int64_t
__wrap_os_time_get_nano(void)
{
   return now_ns;
}

#define TEST_RODATA_HEAP_BYTES                                                 \
   (HK_HEAP_SLOTS * HK_HEAP_DESC_STRIDE_B + HK_HEAP_SLOTS * sizeof(uint32_t))

struct test_fixture {
   struct hk_instance instance;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct agx_bo rodata_heap_bo;
   _Alignas(HK_HEAP_DESC_STRIDE_B) uint8_t rodata_map[TEST_RODATA_HEAP_BYTES];
   struct hk_queue queues[24];
   unsigned queue_count;
};

static struct poly_heap *
fixture_heap_desc(struct test_fixture *f, uint8_t slot)
{
   return (struct poly_heap *)(f->rodata_map + hk_heap_desc_offset(slot));
}

static VkResult
dummy_submit(struct vk_queue *queue, struct vk_queue_submit *submit)
{
   return VK_SUCCESS;
}

static void
fixture_init(struct test_fixture *f, enum agx_chip chip, bool single_queue_reuse)
{
   memset(f, 0, sizeof(*f));
   reset_fake_bos();

   f->instance.vk.alloc = *vk_default_allocator();
   f->pdev.vk.instance = &f->instance.vk;
   f->pdev.queue_family_count = 3;
   f->pdev.queue_families[0] = (struct hk_queue_family){
      .queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT |
                     VK_QUEUE_TRANSFER_BIT,
      .queue_count = HK_ADVERTISED_QUEUES,
   };
   f->pdev.queue_families[1] = (struct hk_queue_family){
      .queue_flags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT,
      .queue_count = HK_ADVERTISED_QUEUES,
   };
   f->pdev.queue_families[2] = (struct hk_queue_family){
      .queue_flags = VK_QUEUE_TRANSFER_BIT,
      .queue_count = HK_ADVERTISED_QUEUES,
   };
   f->pdev.queue_limits = (struct drm_asahi_queue_limits){
      .max_queues = 58,
      .max_in_flight_per_queue = 2,
   };

   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = chip;
   f->dev.dev.fd = -1;
   f->dev.dev.params.features = IQ;
   list_inithead(&f->dev.vk.queues);
   simple_mtx_init(&f->dev.heap_lock, mtx_plain);
   for (unsigned s = 0; s < HK_HEAP_SLOTS; ++s)
      simple_mtx_init(&f->dev.heap_slot_users[s].lock, mtx_plain);

   f->rodata_heap_bo.dev = &f->dev.dev;
   f->rodata_heap_bo.flags = AGX_BO_HOST_PTR | AGX_BO_WRITEBACK;
   f->rodata_heap_bo.size = sizeof(f->rodata_map);
   f->rodata_heap_bo._map = f->rodata_map;
   f->dev.rodata.heap_bo = &f->rodata_heap_bo;
   f->dev.rodata.heap = UINT64_C(0x10000000);
   f->dev.rodata.heap_overflow_addr =
      f->dev.rodata.heap + HK_HEAP_SLOTS * HK_HEAP_DESC_STRIDE_B;
   f->dev.rodata.heap_overflow =
      (uint32_t *)(f->rodata_map + HK_HEAP_SLOTS * HK_HEAP_DESC_STRIDE_B);
   f->dev.heap_slot_reuse_enabled = single_queue_reuse;

   f->pool.vk.base.device = &f->dev.vk;
}

static void
fixture_add_queue(struct test_fixture *f, uint32_t family, uint32_t index,
                  uint8_t ring, VkDeviceQueueCreateFlags flags)
{
   CHECK(f->queue_count < ARRAY_SIZE(f->queues));
   struct hk_queue *q = &f->queues[f->queue_count++];
   memset(q, 0, sizeof(*q));

   const VkDeviceQueueCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .flags = flags,
      .queueFamilyIndex = family,
      .queueCount = index + 1,
   };
   CHECK(vk_queue_init(&q->vk, &f->dev.vk, &info, index) == VK_SUCCESS);
   q->drm.id = UINT32_MAX;
   q->drm.syncobj = 100u + f->queue_count;
   q->drm.virt_ring_idx = ring;
   q->vk.driver_submit = dummy_submit;
   hk_queue_share(&f->dev, q);
}

static void
fixture_clear_queues(struct test_fixture *f)
{
   while (!list_is_empty(&f->dev.vk.queues)) {
      struct vk_queue *q =
         list_last_entry(&f->dev.vk.queues, struct vk_queue, link);
      vk_queue_finish(q);
   }
   f->queue_count = 0;
}

static void
fixture_fini(struct test_fixture *f)
{
   fixture_clear_queues(f);
   hk_device_finish_geometry_heaps(&f->dev);
   simple_mtx_destroy(&f->dev.heap_lock);
   for (unsigned s = 0; s < HK_HEAP_SLOTS; ++s)
      simple_mtx_destroy(&f->dev.heap_slot_users[s].lock);
}

static void
cmd_init(struct test_fixture *f, struct hk_cmd_buffer *cmd)
{
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.device = &f->dev.vk;
   cmd->vk.pool = &f->pool.vk;
   cmd->vk.record_result = VK_SUCCESS;
}

static struct hk_cmd_buffer *
cmd_alloc_array(struct test_fixture *f, unsigned count)
{
   struct hk_cmd_buffer *cmds = calloc(count, sizeof(*cmds));
   CHECK(cmds != NULL);
   for (unsigned i = 0; i < count; ++i)
      cmd_init(f, &cmds[i]);
   return cmds;
}

static struct hk_cmd_buffer *
cmd_alloc(struct test_fixture *f)
{
   return cmd_alloc_array(f, 1);
}

/* Matches hk_flush_render_pass() end-of-pass clear while keeping held mask. */
static void
cmd_end_pass(struct hk_cmd_buffer *cmd)
{
   cmd->uses_heap = false;
   cmd->heap_slot_assigned = false;
   cmd->heap_slot = 0;
}

/* Matches hk_reset_cmd_buffer() -> hk_free_resettable_cmd_buffer(). */
static void
cmd_reset(struct hk_cmd_buffer *cmd)
{
   hk_cmd_release_heap_slots(cmd);
   cmd->uses_heap = false;
   cmd->heap_slot_assigned = false;
   cmd->heap_slot = 0;
   cmd->vk.record_result = VK_SUCCESS;
}

static void
check_no_leases(const struct hk_device *dev)
{
   for (unsigned s = 0; s < HK_HEAP_SLOTS; ++s)
      CHECK(dev->heap_leases[s] == 0);
}

static void
test_queue_topology_gating(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G13G, AGX_CHIP_G15S, AGX_CHIP_G16G,
      AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G18G,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      static struct test_fixture f;
      fixture_init(&f, chips[c], false);

      /* No queues created: conservative false. */
      CHECK(!hk_device_has_single_heap_queue(&f.dev));

      /* Compute-only and transfer-only queues cannot run graphics draws. */
      fixture_add_queue(&f, 1, 0, MEDIUM, 0);
      fixture_add_queue(&f, 2, 0, MEDIUM, 0);
      CHECK(!hk_device_has_single_heap_queue(&f.dev));

      /* Adding one graphics queue yields exactly one heap-capable queue,
       * even alongside independent compute/transfer queues and an internal
       * out-of-range helper queue. */
      fixture_add_queue(&f, 0, 0, MEDIUM, 0);
      CHECK(hk_device_has_single_heap_queue(&f.dev));
      fixture_add_queue(&f, 0, HOST_AS_QUEUE_INDEX, MEDIUM, 0);
      CHECK(hk_device_has_single_heap_queue(&f.dev));

      /* A second independent graphics queue disables reuse so the device
       * retains the original multi-queue ring selection policy. */
      fixture_add_queue(&f, 0, 1, MEDIUM, 0);
      CHECK(!hk_device_has_single_heap_queue(&f.dev));
      fixture_clear_queues(&f);

      /* Two graphics queues serialized onto one backing queue (budget == 1,
       * same class/flags) still have a single heap-capable backing queue. */
      f.dev.dev.params.features = 0;
      fixture_add_queue(&f, 0, 0, MEDIUM, 0);
      fixture_add_queue(&f, 0, 1, MEDIUM, 0);
      CHECK(vk_queue_is_emulated(&f.queues[1].vk));
      CHECK(hk_device_has_single_heap_queue(&f.dev));
      fixture_clear_queues(&f);

      /* Two graphics queues in distinct priority classes without AGX_DBG_1QUEUE
       * keep separate backing queues even when budget == 1 -> must be false. */
      fixture_add_queue(&f, 0, 0, MEDIUM, 0);
      fixture_add_queue(&f, 0, 1, HIGH, 0);
      CHECK(!vk_queue_is_emulated(&f.queues[1].vk));
      CHECK(!hk_device_has_single_heap_queue(&f.dev));
      fixture_clear_queues(&f);

      /* Under AGX_DBG_1QUEUE, distinct priority classes share one backing
       * queue -> serialized topology. */
      f.dev.dev.debug = AGX_DBG_1QUEUE;
      fixture_add_queue(&f, 0, 0, MEDIUM, 0);
      fixture_add_queue(&f, 0, 1, HIGH, 0);
      CHECK(vk_queue_is_emulated(&f.queues[1].vk));
      CHECK(hk_device_has_single_heap_queue(&f.dev));

      fixture_fini(&f);
   }
}

static void
test_sequential_reuse(void)
{
   static struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P, true);

   /* Pre-warm slot 0 as pipeline/shader creation does. */
   CHECK(hk_device_ensure_geometry_heap(&f.dev) == VK_SUCCESS);
   CHECK(fake_bo_create_calls == 1);
   CHECK(f.dev.heap_slots[0] != NULL);
   CHECK(fixture_heap_desc(&f, 0)->base == f.dev.heap_slots[0]->va->addr);
   CHECK(fixture_heap_desc(&f, 0)->size == HK_GEOMETRY_HEAP_SIZE_B);

   struct hk_cmd_buffer *cmd = cmd_alloc(&f);

   for (unsigned i = 0; i < 16; ++i) {
      CHECK(hk_cmd_ensure_geometry_heap(cmd));
      CHECK(cmd->heap_slot_assigned);
      CHECK(cmd->heap_slot == 0);
      CHECK(cmd->heap_leased == BITFIELD_BIT(0));
      CHECK(f.dev.heap_leases[0] == 1);

      /* Second draw in the same pass is an idempotent no-op. */
      CHECK(hk_cmd_ensure_geometry_heap(cmd));
      CHECK(cmd->heap_slot == 0);
      CHECK(f.dev.heap_leases[0] == 1);

      cmd_reset(cmd);
      CHECK(cmd->heap_leased == 0);
      check_no_leases(&f.dev);
   }

   /* Slots 1..7 were never lazily allocated. */
   CHECK(fake_bo_create_calls == 1);
   for (unsigned s = 1; s < HK_HEAP_SLOTS; ++s)
      CHECK(f.dev.heap_slots[s] == NULL);

   free(cmd);
   fixture_fini(&f);
}

static void
test_concurrent_live_and_release(void)
{
   static struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P, true);
   CHECK(hk_device_ensure_geometry_heap(&f.dev) == VK_SUCCESS);

   struct hk_cmd_buffer *cbs = cmd_alloc_array(&f, HK_HEAP_SLOTS);
   for (unsigned i = 0; i < HK_HEAP_SLOTS; ++i) {
      CHECK(hk_cmd_ensure_geometry_heap(&cbs[i]));
      CHECK(cbs[i].heap_slot == i);
      CHECK(cbs[i].heap_leased == BITFIELD_BIT(i));
      CHECK(f.dev.heap_leases[i] == 1);
      CHECK(fixture_heap_desc(&f, i)->base == f.dev.heap_slots[i]->va->addr);
      CHECK(fixture_heap_desc(&f, i)->size == HK_GEOMETRY_HEAP_SIZE_B);
   }
   CHECK(fake_bo_create_calls == HK_HEAP_SLOTS);

   /* Resetting only slot 3's owner lets the next CB reuse slot 3. */
   cmd_reset(&cbs[3]);
   CHECK(f.dev.heap_leases[3] == 0);

   struct hk_cmd_buffer *extra = cmd_alloc(&f);
   CHECK(hk_cmd_ensure_geometry_heap(extra));
   CHECK(extra->heap_slot == 3);
   CHECK(extra->heap_leased == BITFIELD_BIT(3));
   CHECK(f.dev.heap_leases[3] == 1);
   CHECK(fake_bo_create_calls == HK_HEAP_SLOTS);

   cmd_reset(extra);
   for (unsigned i = 0; i < HK_HEAP_SLOTS; ++i)
      cmd_reset(&cbs[i]);
   check_no_leases(&f.dev);

   free(extra);
   free(cbs);
   fixture_fini(&f);
}

/* Reproduces both review counterexamples:
 * - Fill F0..F7 (never submit), reset F_idx, record A then B.
 * - Multi-queue device: retains original round-robin (A=0, B=1 for both).
 * - Single-queue device: A reuses idle F_idx, B advances past F_idx so A != B
 *   (A=0,B=1 for reset F0; A=1,B=2 for reset F1; A=7,B=0 for reset F7).
 */
static void
test_saturated_counterexample(unsigned reset_idx, bool multi_queue)
{
   static struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P, false);
   fixture_add_queue(&f, 0, 0, MEDIUM, 0);
   if (multi_queue)
      fixture_add_queue(&f, 0, 1, MEDIUM, 0);
   f.dev.heap_slot_reuse_enabled = hk_device_has_single_heap_queue(&f.dev);
   CHECK(f.dev.heap_slot_reuse_enabled == !multi_queue);

   struct hk_cmd_buffer *fillers = cmd_alloc_array(&f, HK_HEAP_SLOTS);
   for (unsigned i = 0; i < HK_HEAP_SLOTS; ++i) {
      CHECK(hk_cmd_ensure_geometry_heap(&fillers[i]));
      CHECK(fillers[i].heap_slot == i);
   }

   cmd_reset(&fillers[reset_idx]);

   struct hk_cmd_buffer *pair = cmd_alloc_array(&f, 2);
   struct hk_cmd_buffer *a = &pair[0];
   struct hk_cmd_buffer *b = &pair[1];
   CHECK(hk_cmd_ensure_geometry_heap(a));
   CHECK(hk_cmd_ensure_geometry_heap(b));

   CHECK(a->heap_slot != b->heap_slot);
   if (multi_queue) {
      /* Exact original round-robin slot selection is preserved on multi-queue
       * devices while command-buffer leases are tracked for safe resizing. */
      CHECK(a->heap_slot == 0);
      CHECK(b->heap_slot == 1);
      CHECK(a->heap_leased == BITFIELD_BIT(0));
      CHECK(b->heap_leased == BITFIELD_BIT(1));
      CHECK(f.dev.heap_leases[0] == (reset_idx == 0 ? 1u : 2u));
      CHECK(f.dev.heap_leases[1] == (reset_idx == 1 ? 1u : 2u));
   } else {
      CHECK(a->heap_slot == reset_idx);
      CHECK(b->heap_slot == (reset_idx + 1) % HK_HEAP_SLOTS);
      CHECK(f.dev.heap_leases[a->heap_slot] == 1);
      CHECK(f.dev.heap_leases[b->heap_slot] == 2);
   }

   cmd_reset(a);
   cmd_reset(b);
   for (unsigned i = 0; i < HK_HEAP_SLOTS; ++i)
      cmd_reset(&fillers[i]);
   check_no_leases(&f.dev);

   if (multi_queue) {
      now_ns += ONE_SECOND_NS + 1;
      cmd_reset(a);
      CHECK(p_atomic_read(&f.dev.heap_idle_extra) == 0);
      CHECK(fake_bo_unref_calls == 0);
      for (unsigned s = 0; s < HK_HEAP_SLOTS; ++s) {
         CHECK(f.dev.heap_slots[s] != NULL);
         CHECK(f.dev.heap_idle_ns[s] == 0);
      }
   }

   free(pair);
   free(fillers);
   fixture_fini(&f);
}

enum test_trim_loss_mode {
   TEST_TRIM_HEALTHY,
   TEST_TRIM_VK_LOST,
   TEST_TRIM_VM_ERROR_MIRROR,
};

static void
test_idle_trim(enum test_trim_loss_mode mode)
{
   static struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P, true);

   struct hk_cmd_buffer *cbs = cmd_alloc_array(&f, 3);
   struct hk_cmd_buffer *a = &cbs[0];
   struct hk_cmd_buffer *b = &cbs[1];
   struct hk_cmd_buffer *live = &cbs[2];
   CHECK(hk_cmd_ensure_geometry_heap(a) && a->heap_slot == 0);
   CHECK(hk_cmd_ensure_geometry_heap(b) && b->heap_slot == 1);
   CHECK(hk_cmd_ensure_geometry_heap(live) && live->heap_slot == 2);
   struct agx_bo *slot0 = f.dev.heap_slots[0];
   struct agx_bo *slot1 = f.dev.heap_slots[1];
   struct agx_bo *slot2 = f.dev.heap_slots[2];

   cmd_reset(a);
   cmd_reset(b);
   CHECK(p_atomic_read(&f.dev.heap_idle_extra) == 1);

   now_ns += ONE_SECOND_NS;
   cmd_reset(a);
   CHECK(f.dev.heap_slots[1] == slot1);
   CHECK(fake_bo_unref_calls == 0);

   int32_t vm_error = 1;
   bool keep = mode != TEST_TRIM_HEALTHY;
   if (mode == TEST_TRIM_VK_LOST) {
      f.dev.vk._lost.reported = true;
      p_atomic_set(&f.dev.vk._lost.lost, 1);
      CHECK(vk_device_is_lost(&f.dev.vk));
   } else if (mode == TEST_TRIM_VM_ERROR_MIRROR) {
      f.dev.vm_status_mirror.word = &vm_error;
      CHECK(!vk_device_is_lost_no_report(&f.dev.vk));
      CHECK(hk_device_lost_or_vm_error(&f.dev));
   }

   ++now_ns;
   cmd_reset(a);
   CHECK(f.dev.heap_slots[0] == slot0);
   CHECK(f.dev.heap_slots[2] == slot2);
   CHECK(f.dev.heap_slots[1] == (keep ? slot1 : NULL));
   CHECK(p_atomic_read(&f.dev.heap_idle_extra) == (keep ? 1u : 0u));
   CHECK(fake_bo_unref_calls == (keep ? 0u : 1u));

   if (!keep) {
      CHECK(f.dev.heap_idle_ns[1] == 0);
      CHECK(hk_cmd_ensure_geometry_heap(a) && a->heap_slot == 0);
      CHECK(hk_cmd_ensure_geometry_heap(b) && b->heap_slot == 1);
      CHECK(f.dev.heap_slots[1] != slot1);
      CHECK(fixture_heap_desc(&f, 1)->base == f.dev.heap_slots[1]->va->addr);
      CHECK(fixture_heap_desc(&f, 1)->size == HK_GEOMETRY_HEAP_SIZE_B);
      cmd_reset(a);
      cmd_reset(b);
   }

   cmd_reset(live);
   check_no_leases(&f.dev);
   free(cbs);
   fixture_fini(&f);
}

static void
test_multipass_wraparound_and_double_reset(void)
{
   static struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P, true);

   struct hk_cmd_buffer *cmd = cmd_alloc(&f);

   /* 18 heap-using passes in a single command buffer. */
   for (unsigned p = 0; p < 18; ++p) {
      CHECK(hk_cmd_ensure_geometry_heap(cmd));
      CHECK(cmd->heap_slot == p % HK_HEAP_SLOTS);
      cmd_end_pass(cmd);
   }

   CHECK(cmd->heap_leased == 0xffu);
   for (unsigned s = 0; s < HK_HEAP_SLOTS; ++s)
      CHECK(f.dev.heap_leases[s] == 1);

   cmd_reset(cmd);
   CHECK(cmd->heap_leased == 0);
   check_no_leases(&f.dev);

   /* Double reset / destroy is a safe no-op. */
   cmd_reset(cmd);
   check_no_leases(&f.dev);

   free(cmd);
   fixture_fini(&f);
}

static void
test_oom_and_map_failure_cleanup(void)
{
   static struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P, true);

   /* With no allocated slots, an allocation failure sets the recording error. */
   struct hk_cmd_buffer *c0 = cmd_alloc(&f);
   fail_create_on_call = 1;
   CHECK(!hk_cmd_ensure_geometry_heap(c0));
   CHECK(c0->vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   CHECK(!c0->heap_slot_assigned);
   CHECK(c0->heap_leased == 0);
   check_no_leases(&f.dev);

   /* A failed slot-1 allocation falls back to allocated slot 0. */
   fail_create_on_call = 0;
   cmd_reset(c0);
   CHECK(hk_cmd_ensure_geometry_heap(c0));
   CHECK(c0->heap_slot == 0);
   CHECK(f.dev.heap_leases[0] == 1);

   struct hk_cmd_buffer *c1 = cmd_alloc(&f);
   fail_create_on_call = -1;
   CHECK(hk_cmd_ensure_geometry_heap(c1));
   CHECK(c1->heap_slot == 0);
   CHECK(c1->heap_leased == BITFIELD_BIT(0));
   CHECK(f.dev.heap_leases[1] == 0);
   CHECK(f.dev.heap_leases[0] == 2);

   /* A second pass in c0 already holds a lease on the fallback slot. */
   cmd_end_pass(c0);
   CHECK(hk_cmd_ensure_geometry_heap(c0));
   CHECK(c0->heap_slot == 0);
   CHECK(f.dev.heap_leases[1] == 0);
   CHECK(f.dev.heap_leases[0] == 2);

   cmd_reset(c0);
   cmd_reset(c1);
   check_no_leases(&f.dev);
   free(c1);
   free(c0);
   fixture_fini(&f);

   /* A failed descriptor map unreferences the unpublished heap BO. */
   fixture_init(&f, AGX_CHIP_G17P, true);
   f.rodata_heap_bo._map = NULL;
   struct hk_cmd_buffer *cmap = cmd_alloc(&f);
   CHECK(!hk_cmd_ensure_geometry_heap(cmap));
   CHECK(cmap->vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   CHECK(fake_bo_create_calls == 1);
   CHECK(fake_bo_unref_calls == 1);
   CHECK(f.dev.heap_slots[0] == NULL);
   CHECK(cmap->heap_leased == 0);
   check_no_leases(&f.dev);
   free(cmap);
   fixture_fini(&f);
}

static void
test_oom_rotates_across_allocated_slots(void)
{
   static struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P, true);

   struct hk_cmd_buffer *cbs = cmd_alloc_array(&f, 3);
   for (unsigned i = 0; i < 3; ++i)
      CHECK(hk_cmd_ensure_geometry_heap(&cbs[i]) && cbs[i].heap_slot == i);

   cmd_reset(&cbs[1]);
   now_ns += ONE_SECOND_NS + 1;
   cmd_reset(&cbs[1]);
   CHECK(f.dev.heap_slots[1] == NULL);
   fail_create_on_call = -1;

   /* The cursor starts at 3, wraps to 0, then skips the trimmed slot 1. */
   CHECK(hk_cmd_ensure_geometry_heap(&cbs[1]) && cbs[1].heap_slot == 0);
   cmd_end_pass(&cbs[1]);
   CHECK(hk_cmd_ensure_geometry_heap(&cbs[1]) && cbs[1].heap_slot == 2);
   CHECK(cbs[1].heap_leased == (BITFIELD_BIT(0) | BITFIELD_BIT(2)));
   CHECK(f.dev.heap_leases[0] == 2 && f.dev.heap_leases[2] == 2);

   for (unsigned i = 0; i < 3; ++i)
      cmd_reset(&cbs[i]);
   check_no_leases(&f.dev);
   free(cbs);
   fixture_fini(&f);
}

static void
test_agx2_ring_and_growth(void)
{
   const enum agx_chip chips[] = {AGX_CHIP_G13G, AGX_CHIP_G14G};
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      static struct test_fixture f;
      fixture_init(&f, chips[c], true);
      f.dev.heap_slot_size_B = HK_GEOMETRY_HEAP_SIZE_B;
      f.dev.heap_slot_max_B = 512 * (UINT64_C(1) << 20);
      uint32_t status[HK_HEAP_SLOTS] = {0};
      f.dev.rodata.heap_overflow = status;

      struct hk_cmd_buffer *pair = cmd_alloc_array(&f, 2);
      struct hk_cmd_buffer *a = &pair[0];
      struct hk_cmd_buffer *b = &pair[1];
      CHECK(hk_cmd_ensure_geometry_heap(a));
      CHECK(hk_cmd_ensure_geometry_heap(b));
      CHECK(a->heap_slot == 0 && b->heap_slot == 1);
      CHECK(a->heap_leased == BITFIELD_BIT(0) && b->heap_leased == BITFIELD_BIT(1));
      CHECK(fake_bo_create_calls == 2);

      /* Overflow on slot 0 grows slot size for subsequent leases on AGX2 too. */
      status[0] = 128;
      hk_device_grow_geometry_heap(&f.dev);
      CHECK(f.dev.heap_slot_size_B == 256 * (UINT64_C(1) << 20));
      CHECK(status[0] == 0);

      cmd_reset(a);
      cmd_reset(b);
      check_no_leases(&f.dev);

      /* Idle slot 0 is resized to 256 MiB when leased next. */
      CHECK(hk_cmd_ensure_geometry_heap(a));
      CHECK(a->heap_slot == 0 &&
            f.dev.heap_slot_bytes[0] == 256 * (UINT64_C(1) << 20));
      cmd_reset(a);
      check_no_leases(&f.dev);
      free(pair);
      fixture_fini(&f);
   }
}

/* The queues of G13 and G14 on legacy drm/asahi never overlap work, so live
 * command buffers share one slot instead of pinning one each. */
static void
test_serialized_queue_shares_slot(bool resize_oom)
{
   const uint32_t grown_B = 256u << 20;
   static struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G14G, true);
   f.dev.heap_queue_serialized = true;
   f.dev.heap_slot_size_B = HK_GEOMETRY_HEAP_SIZE_B;
   f.dev.heap_slot_max_B = 512u << 20;
   uint32_t status[HK_HEAP_SLOTS] = {0};
   f.dev.rodata.heap_overflow = status;

   struct hk_cmd_buffer *cbs = cmd_alloc_array(&f, 4);
   for (unsigned i = 0; i < 3; ++i) {
      CHECK(hk_cmd_ensure_geometry_heap(&cbs[i]));
      CHECK(cbs[i].heap_slot == 0 && cbs[i].heap_leased == BITFIELD_BIT(0));
   }
   CHECK(fake_bo_create_calls == 1 && f.dev.heap_leases[0] == 3);

   /* After an overflow the held slot is too small to share. */
   status[0] = 128;
   hk_device_grow_geometry_heap(&f.dev);
   CHECK(f.dev.heap_slot_size_B == grown_B);
   CHECK(hk_cmd_ensure_geometry_heap(&cbs[3]));
   CHECK(cbs[3].heap_slot == 1 && f.dev.heap_slot_bytes[1] == grown_B);
   CHECK(fake_bo_create_calls == 2);

   /* While slot 0 is held, the others share the larger slot. */
   cmd_reset(&cbs[0]);
   CHECK(hk_cmd_ensure_geometry_heap(&cbs[0]));
   CHECK(cbs[0].heap_slot == 1 && fake_bo_create_calls == 2);

   /* Slot 0 drains. The next lease grows it, or shares slot 1 when that
    * allocation fails; it never gets the small slot. */
   cmd_reset(&cbs[1]);
   cmd_reset(&cbs[2]);
   CHECK(f.dev.heap_leases[0] == 0 && f.dev.heap_leases[1] == 2);
   if (resize_oom)
      fail_create_on_call = fake_bo_create_calls + 1;
   CHECK(hk_cmd_ensure_geometry_heap(&cbs[1]));
   CHECK(cbs[1].heap_slot == (resize_oom ? 1 : 0));
   CHECK(f.dev.heap_slot_bytes[cbs[1].heap_slot] == grown_B);
   fail_create_on_call = 0;

   if (!resize_oom) {
      /* From then on slot 0 takes every lease, idle slot 1 or not, and slot 1
       * is trimmed. */
      cmd_reset(&cbs[0]);
      cmd_reset(&cbs[3]);
      CHECK(hk_cmd_ensure_geometry_heap(&cbs[0]) && cbs[0].heap_slot == 0);
      now_ns += ONE_SECOND_NS + 1;
      cmd_reset(&cbs[0]);
      CHECK(f.dev.heap_slots[0] && !f.dev.heap_slots[1]);
   }

   for (unsigned i = 0; i < 4; ++i)
      cmd_reset(&cbs[i]);
   check_no_leases(&f.dev);
   free(cbs);
   fixture_fini(&f);
}

static void
test_serialized_tess_outputs(void)
{
   static struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G14G, true);
   hk_device_init_cmd_bos(&f.dev);
   f.dev.heap_queue_serialized = true;

   enum { recordings = 12, pairs = 48, size = HK_CMD_SLAB_MAX_SIZE / 2 };
   struct hk_cmd_buffer *cmds = cmd_alloc_array(&f, recordings + 1);
   uint64_t addr[pairs];
   for (unsigned i = 0; i <= recordings; i++) {
      CHECK(hk_cmd_ensure_geometry_heap(&cmds[i]));
      cmds[i].current_cs.gfx = calloc(1, sizeof(struct hk_cs));
      CHECK(cmds[i].current_cs.gfx);
   }
   unsigned before = fake_bo_next;
   for (unsigned i = 0; i < recordings; i++) {
      for (unsigned j = 0; j < pairs; j++) {
         uint64_t vs = hk_cmd_alloc_tess_output(&cmds[i], size);
         uint64_t tcs = hk_cmd_alloc_tess_output(&cmds[i], size);
         CHECK(vs && tcs == vs + size);
         if (!i) {
            CHECK(!j || vs >= addr[j - 1] + 2 * size);
            addr[j] = vs;
         }
         CHECK(vs == addr[j]);
      }
      CHECK(fake_bo_next == before + pairs);
   }

   /* Growth and eviction must leave recorded addresses backed. */
   struct agx_bo *first = &fake_bos[before].bo;
   struct agx_bo *last = &fake_bos[before + pairs - 1].bo;
   CHECK(first->refcnt == recordings + 1);
   uint64_t grown = hk_cmd_alloc_tess_output(&cmds[recordings], 3 * size);
   CHECK(grown && grown != addr[0] && first->refcnt == recordings);
   CHECK(hk_device_evict_cmd_large_bos(&f.dev));
   CHECK(last->refcnt == recordings);
   CHECK(hk_cmd_alloc_tess_output(&cmds[0], size));
   CHECK(fake_bo_next == before + pairs + 2);
   /* Only one actual slab remains after resuming at a nonzero index. */
   CHECK(hk_device_drain_cmd_bos(&f.dev) == 1);
   CHECK(hk_device_drain_cmd_bos(&f.dev) == 0);

   for (unsigned i = 0; i <= recordings; i++) {
      hk_cmd_buffer_release_bos(&cmds[i], &f.dev.dev);
      util_dynarray_fini(&cmds[i].large_bos);
      free(cmds[i].retained_set);
      free(cmds[i].current_cs.gfx);
      cmd_reset(&cmds[i]);
   }
   free(cmds);
   hk_device_finish_cmd_bos(&f.dev);
   for (unsigned i = before; i < fake_bo_next; i++)
      CHECK(!fake_bos[i].bo.refcnt);
   check_no_leases(&f.dev);
   fixture_fini(&f);
}

static void
test_queue_serialized(void)
{
   static struct test_fixture f;
   const enum agx_chip chips[] = {AGX_CHIP_G13G, AGX_CHIP_G14G, AGX_CHIP_G15S};
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      fixture_init(&f, chips[c], true);
      CHECK(hk_queue_serialized(&f.dev) == (chips[c] != AGX_CHIP_G15S));

      /* drm/aurora overlaps work on every chip. */
      f.dev.dev.aurora_v2 = (void *)&f;
      CHECK(!hk_queue_serialized(&f.dev));
      f.dev.dev.aurora_v2 = NULL;
      fixture_fini(&f);
   }
}

static void *
stress_worker(void *ptr)
{
   struct test_fixture *f = ptr;
   const unsigned cb_count = 4;
   struct hk_cmd_buffer *cbs = cmd_alloc_array(f, cb_count);

   for (unsigned iter = 0; iter < 500; ++iter) {
      struct agx_bo *held_bo[4] = {0};
      uint32_t held_size[4] = {0};
      for (unsigned i = 0; i < cb_count; ++i) {
         CHECK(hk_cmd_ensure_geometry_heap(&cbs[i]));
         const uint8_t s = cbs[i].heap_slot;
         CHECK(s < HK_HEAP_SLOTS);
         held_bo[i] = __atomic_load_n(&f->dev.heap_slots[s], __ATOMIC_ACQUIRE);
         held_size[i] = f->dev.heap_slot_bytes[s];
         CHECK(held_bo[i] != NULL);
         CHECK(fixture_heap_desc(f, s)->base == held_bo[i]->va->addr);
         CHECK(fixture_heap_desc(f, s)->size == held_size[i]);
         if ((iter + i) % 3 == 0) {
            cmd_end_pass(&cbs[i]);
            CHECK(hk_cmd_ensure_geometry_heap(&cbs[i]));
            CHECK(cbs[i].heap_slot < HK_HEAP_SLOTS);
         }
      }
      /* Verify the last leased slot of each CB stayed immutable while held. */
      for (unsigned i = 0; i < cb_count; ++i) {
         const uint8_t s = cbs[i].heap_slot;
         struct agx_bo *bo =
            __atomic_load_n(&f->dev.heap_slots[s], __ATOMIC_ACQUIRE);
         CHECK(bo != NULL);
         CHECK(fixture_heap_desc(f, s)->base == bo->va->addr);
         CHECK(fixture_heap_desc(f, s)->size == f->dev.heap_slot_bytes[s]);
         if ((iter + i) % 3 != 0) {
            CHECK(bo == held_bo[i]);
            CHECK(f->dev.heap_slot_bytes[s] == held_size[i]);
         }
         cmd_reset(&cbs[i]);
      }
   }
   free(cbs);
   return NULL;
}

static void
test_multithreaded_stress(void)
{
   for (unsigned mode = 0; mode < 2; ++mode) {
      static struct test_fixture f;
      uint32_t status[HK_HEAP_SLOTS] = {0};
      fixture_init(&f, AGX_CHIP_G17P, mode == 0);
      f.dev.heap_slot_size_B = HK_GEOMETRY_HEAP_SIZE_B;
      f.dev.heap_slot_max_B = 512 * (UINT64_C(1) << 20);
      f.dev.rodata.heap_overflow = status;

      /* Pre-allocate all slots at 128 MiB, then grow target size to 256 MiB
       * so concurrent workers race on resizing idle slots while other threads
       * hold leases on active slots. */
      struct hk_cmd_buffer *seed = cmd_alloc_array(&f, HK_HEAP_SLOTS);
      for (unsigned i = 0; i < HK_HEAP_SLOTS; ++i)
         CHECK(hk_cmd_ensure_geometry_heap(&seed[i]));
      for (unsigned i = 0; i < HK_HEAP_SLOTS; ++i)
         cmd_reset(&seed[i]);
      free(seed);
      check_no_leases(&f.dev);

      status[0] = 128;
      messages = 0;
      hk_device_grow_geometry_heap(&f.dev);
      CHECK(f.dev.heap_slot_size_B == 256 * (UINT64_C(1) << 20));
      messages = 0;

      pthread_t threads[4];
      for (unsigned t = 0; t < ARRAY_SIZE(threads); ++t)
         CHECK(pthread_create(&threads[t], NULL, stress_worker, &f) == 0);
      for (unsigned t = 0; t < ARRAY_SIZE(threads); ++t)
         CHECK(pthread_join(threads[t], NULL) == 0);

      /* 4 threads x 4 live CBs = 16 > HK_HEAP_SLOTS exercises saturation under
       * concurrency; after all threads reset, every refcount must return to 0. */
      check_no_leases(&f.dev);
      fixture_fini(&f);
   }
}

#define MIB (UINT64_C(1) << 20)

/* A pass overflows a slot (each slot reports into its own word): lease-mode
 * devices double the slot size (up to heap_slot_max_B). Held slots keep their
 * size and may report again; new and idle slots come back at the new size. At
 * the cap, and on a round-robin ring once all slots are allocated, the size
 * stays. Each kind of report is logged. */
static void
test_overflow_grows_slots(void)
{
   static struct test_fixture f;
   uint32_t status[HK_HEAP_SLOTS] = {0};
   fixture_init(&f, AGX_CHIP_G17P, true);
   f.dev.heap_slot_size_B = HK_GEOMETRY_HEAP_SIZE_B;
   f.dev.heap_slot_max_B = 512 * MIB;
   f.dev.rodata.heap_overflow = status;
   messages = 0;
   CHECK(hk_device_ensure_geometry_heap(&f.dev) == VK_SUCCESS);
   CHECK(f.dev.heap_slot_bytes[0] == 128 * MIB);

   struct hk_cmd_buffer *cbs = cmd_alloc_array(&f, 5);
   struct hk_cmd_buffer *a = &cbs[0];
   struct hk_cmd_buffer *b = &cbs[1];
   struct hk_cmd_buffer *c = &cbs[2];
   struct hk_cmd_buffer *d = &cbs[3];
   struct hk_cmd_buffer *e = &cbs[4];
   CHECK(hk_cmd_ensure_geometry_heap(a));
   CHECK(a->heap_slot == 0 && fixture_heap_desc(&f, 0)->size == 128 * MIB);

   /* A's 128 MiB slot overflowed: the slots grow. */
   status[0] = 128;
   hk_device_grow_geometry_heap(&f.dev);
   CHECK(f.dev.heap_slot_size_B == 256 * MIB);
   CHECK(status[0] == 0);
   CHECK(one_message("get 256 MiB"));

   /* A still holds slot 0 at its old size; B gets a new 256 MiB slot. */
   CHECK(hk_cmd_ensure_geometry_heap(b));
   CHECK(b->heap_slot == 1);
   CHECK(fixture_heap_desc(&f, 0)->size == 128 * MIB);
   CHECK(fixture_heap_desc(&f, 1)->size == 256 * MIB);
   CHECK(f.dev.heap_slot_bytes[1] == 256 * MIB);
   CHECK(fixture_heap_desc(&f, 1)->base == f.dev.heap_slots[1]->va->addr);

   /* A is submitted again and again without re-recording. */
   for (unsigned i = 0; i < 3; ++i) {
      status[0] = 128;
      hk_device_grow_geometry_heap(&f.dev);
      CHECK(status[0] == 0 && f.dev.heap_slot_size_B == 256 * MIB);
   }
   CHECK(one_message("until it is recorded again"));

   /* An index copy over the size limit: no larger slots. */
   for (unsigned i = 0; i < 3; ++i) {
      status[0] = status[1] = LIBAGX_HEAP_REPORT_SIZE;
      hk_device_grow_geometry_heap(&f.dev);
      CHECK(status[0] == 0 && status[1] == 0);
      CHECK(f.dev.heap_slot_size_B == 256 * MIB);
   }
   CHECK(one_message("too large a copy"));

   /* Once A is reset, slot 0 is idle and is replaced when next leased. The
    * old BO stays alive on heap_retired_bos across resize (never unreferenced
    * synchronously) and is reaped on the next safe reap opportunity. */
   struct agx_bo *old_slot0 = f.dev.heap_slots[0];
   const uint32_t unrefs = fake_bo_unref_calls;
   cmd_reset(a);
   CHECK(hk_cmd_ensure_geometry_heap(c));
   CHECK(c->heap_slot == 0);
   CHECK(fixture_heap_desc(&f, 0)->size == 256 * MIB);
   CHECK(f.dev.heap_slot_bytes[0] == 256 * MIB);
   CHECK(f.dev.heap_slots[0]->size == 256 * MIB);
   CHECK(fixture_heap_desc(&f, 0)->base == f.dev.heap_slots[0]->va->addr);
   CHECK(fake_bo_unref_calls == unrefs);
   CHECK(p_atomic_read(&old_slot0->refcnt) == 1);
   CHECK(f.dev.heap_retired_bos != NULL);
   hk_device_reap_retired_heap_bos(&f.dev);
   CHECK(fake_bo_unref_calls == unrefs + 1);
   CHECK(p_atomic_read(&old_slot0->refcnt) == 0);
   CHECK(f.dev.heap_retired_bos == NULL);

   /* A late report about the replaced 128 MiB BO: cleared. */
   status[0] = 128;
   f.dev.heap_stale_logged = false;
   hk_device_grow_geometry_heap(&f.dev);
   CHECK(status[0] == 0 && f.dev.heap_slot_size_B == 256 * MIB);
   CHECK(messages == 0);

   /* Two slots of the current size report at once: one doubling. */
   status[0] = 256;
   status[1] = 256;
   hk_device_grow_geometry_heap(&f.dev);
   CHECK(f.dev.heap_slot_size_B == 512 * MIB);
   CHECK(status[0] == 0 && status[1] == 0);
   CHECK(messages == 2 &&
         strstr(last_message, "until it is recorded again"));
   messages = 0;

   /* At the cap the draws are left out, and the device stays. */
   CHECK(hk_cmd_ensure_geometry_heap(d));
   CHECK(d->heap_slot == 2 && f.dev.heap_slot_bytes[2] == 512 * MIB);
   for (unsigned i = 0; i < 3; ++i) {
      status[2] = 512;
      hk_device_grow_geometry_heap(&f.dev);
      CHECK(f.dev.heap_slot_size_B == 512 * MIB && status[2] == 0);
   }
   CHECK(one_message("the largest on this device"));

   /* A replacement that cannot be allocated keeps the old slot. */
   cmd_reset(b);
   cmd_reset(c);
   cmd_reset(d);
   fail_create_on_call = -1;
   CHECK(hk_cmd_ensure_geometry_heap(e));
   CHECK(e->heap_slot == 0);
   CHECK(f.dev.heap_slots[0] != NULL);
   CHECK(fixture_heap_desc(&f, 0)->size == 256 * MIB);
   CHECK(f.dev.heap_slot_bytes[0] == 256 * MIB);
   CHECK(fixture_heap_desc(&f, 0)->base == f.dev.heap_slots[0]->va->addr);
   cmd_reset(e);
   fail_create_on_call = 0;
   check_no_leases(&f.dev);
   fixture_fini(&f);

   /* A slot whose BO came out of the cache larger than requested is still
    * replaced by its requested size, the size its descriptor holds. */
   fixture_init(&f, AGX_CHIP_G17P, true);
   f.dev.heap_slot_size_B = HK_GEOMETRY_HEAP_SIZE_B;
   f.dev.heap_slot_max_B = 512 * MIB;
   f.dev.rodata.heap_overflow = status;
   fake_bo_oversize = true;
   CHECK(hk_device_ensure_geometry_heap(&f.dev) == VK_SUCCESS);
   CHECK(f.dev.heap_slots[0]->size == 256 * MIB);
   CHECK(f.dev.heap_slot_bytes[0] == 128 * MIB);
   cmd_init(&f, a);
   CHECK(hk_cmd_ensure_geometry_heap(a));
   status[0] = 128;
   hk_device_grow_geometry_heap(&f.dev);
   CHECK(f.dev.heap_slot_size_B == 256 * MIB);
   cmd_reset(a);
   CHECK(hk_cmd_ensure_geometry_heap(a));
   CHECK(a->heap_slot == 0 && fixture_heap_desc(&f, 0)->size == 256 * MIB);
   CHECK(f.dev.heap_slot_bytes[0] == 256 * MIB);
   cmd_reset(a);
   free(cbs);
   fake_bo_oversize = false;
   fixture_fini(&f);

   /* All slots held: a new recording shares a slot of the current size
    * rather than one held since before the growth. */
   fixture_init(&f, AGX_CHIP_G17P, true);
   f.dev.heap_slot_size_B = HK_GEOMETRY_HEAP_SIZE_B;
   f.dev.heap_slot_max_B = 512 * MIB;
   f.dev.rodata.heap_overflow = status;
   struct hk_cmd_buffer *held = cmd_alloc_array(&f, HK_HEAP_SLOTS);
   struct hk_cmd_buffer *late = cmd_alloc_array(&f, 2);
   for (unsigned i = 0; i < HK_HEAP_SLOTS; ++i) {
      CHECK(hk_cmd_ensure_geometry_heap(&held[i]));
      CHECK(held[i].heap_slot == i);
   }
   status[3] = 128;
   hk_device_grow_geometry_heap(&f.dev);
   CHECK(f.dev.heap_slot_size_B == 256 * MIB);
   cmd_reset(&held[5]);
   CHECK(hk_cmd_ensure_geometry_heap(&held[5]));
   CHECK(held[5].heap_slot == 5 && f.dev.heap_slot_bytes[5] == 256 * MIB);
   for (unsigned i = 0; i < 2; ++i) {
      CHECK(hk_cmd_ensure_geometry_heap(&late[i]));
      CHECK(late[i].heap_slot == 5);
   }
   for (unsigned i = 0; i < HK_HEAP_SLOTS; ++i)
      cmd_reset(&held[i]);
   cmd_reset(&late[0]);
   cmd_reset(&late[1]);
   check_no_leases(&f.dev);
   free(late);
   free(held);
   fixture_fini(&f);

   /* Round-robin ring (several backing graphics queues): grows up to
    * heap_slot_max_B even after all HK_HEAP_SLOTS slots have been allocated,
    * keeps leased (in-flight) slots intact, resizes idle GPU-complete slots in
    * place when next chosen with deferred BO retirement, and caps honestly at
    * heap_slot_max_B. */
   fixture_init(&f, AGX_CHIP_G17P, false);
   f.dev.heap_slot_size_B = HK_GEOMETRY_HEAP_SIZE_B;
   f.dev.heap_slot_max_B = 1024 * MIB;
   f.dev.rodata.heap_overflow = status;
   struct hk_cmd_buffer *mq = cmd_alloc_array(&f, HK_HEAP_SLOTS + 4);
   CHECK(hk_cmd_ensure_geometry_heap(&mq[0]));
   CHECK(mq[0].heap_slot == 0 && f.dev.heap_slot_bytes[0] == 128 * MIB);

   /* Overflow on slot 0 grows heap_slot_size_B from 128 -> 256 MiB. */
   status[0] = 128;
   messages = 0;
   hk_device_grow_geometry_heap(&f.dev);
   CHECK(f.dev.heap_slot_size_B == 256 * MIB && status[0] == 0);
   CHECK(one_message("get 256 MiB"));

   /* Allocate slots 1..6 at 256 MiB, leaving slot 7 unallocated. */
   for (unsigned i = 1; i < HK_HEAP_SLOTS - 1; ++i) {
      CHECK(hk_cmd_ensure_geometry_heap(&mq[i]));
      CHECK(mq[i].heap_slot == i && f.dev.heap_slot_bytes[i] == 256 * MIB);
   }
   CHECK(f.dev.heap_slots[HK_HEAP_SLOTS - 1] == NULL);

   /* Overflow on 256 MiB slot 1 grows to 512 MiB. */
   status[1] = 256;
   hk_device_grow_geometry_heap(&f.dev);
   CHECK(f.dev.heap_slot_size_B == 512 * MIB && status[1] == 0);
   CHECK(one_message("get 512 MiB"));

   /* OOM trying to allocate slot 7 at 512 MiB from start == 0 falls back to a
    * 256 MiB slot (slot 1), never regressing to 128 MiB slot 0. */
   f.dev.heap_next_slot = 0;
   fail_create_on_call = -1;
   CHECK(hk_cmd_ensure_geometry_heap(&mq[HK_HEAP_SLOTS - 1]));
   CHECK(mq[HK_HEAP_SLOTS - 1].heap_slot == 1 &&
         f.dev.heap_slot_bytes[1] == 256 * MIB);
   CHECK(f.dev.heap_slots[HK_HEAP_SLOTS - 1] == NULL);
   fail_create_on_call = 0;

   /* Once allocation succeeds, the next CB allocates unallocated slot 7 at
    * 512 MiB; wrapping around keeps picking 512 MiB slot 7. */
   CHECK(hk_cmd_ensure_geometry_heap(&mq[HK_HEAP_SLOTS]));
   CHECK(mq[HK_HEAP_SLOTS].heap_slot == HK_HEAP_SLOTS - 1 &&
         f.dev.heap_slot_bytes[HK_HEAP_SLOTS - 1] == 512 * MIB);
   CHECK(hk_cmd_ensure_geometry_heap(&mq[HK_HEAP_SLOTS + 1]));
   CHECK(mq[HK_HEAP_SLOTS + 1].heap_slot == HK_HEAP_SLOTS - 1 &&
         f.dev.heap_slot_bytes[HK_HEAP_SLOTS - 1] == 512 * MIB);

   /* Repeated overflow on still-leased 128 MiB slot 0 logs stale once. */
   status[0] = 128;
   hk_device_grow_geometry_heap(&f.dev);
   CHECK(f.dev.heap_slot_size_B == 512 * MIB && status[0] == 0);
   CHECK(one_message("until it is recorded again"));

   /* All 8 slots are allocated (0=128, 1..6=256, 7=512). Overflow on 512 MiB
    * slot 7 still grows heap_slot_size_B to 1024 MiB (heap_slot_max_B). */
   status[HK_HEAP_SLOTS - 1] = 512;
   hk_device_grow_geometry_heap(&f.dev);
   CHECK(f.dev.heap_slot_size_B == 1024 * MIB &&
         status[HK_HEAP_SLOTS - 1] == 0);
   CHECK(one_message("get 1024 MiB"));

   /* Once an undersized slot becomes idle, the next CB resizes it to 1024 MiB
    * and retires its old BO lazily; overflowing at 1024 MiB then logs dropped
    * once. */
   cmd_reset(&mq[0]);
   CHECK(f.dev.heap_leases[0] == 0);
   const uint32_t mq_unrefs = fake_bo_unref_calls;
   struct agx_bo *mq_old0 = f.dev.heap_slots[0];
   CHECK(hk_cmd_ensure_geometry_heap(&mq[HK_HEAP_SLOTS + 2]));
   CHECK(mq[HK_HEAP_SLOTS + 2].heap_slot == 0 &&
         f.dev.heap_slot_bytes[0] == 1024 * MIB &&
         fixture_heap_desc(&f, 0)->size == 1024 * MIB &&
         fixture_heap_desc(&f, 0)->base == f.dev.heap_slots[0]->va->addr);
   CHECK(fake_bo_unref_calls == mq_unrefs);
   CHECK(p_atomic_read(&mq_old0->refcnt) == 1);

   status[0] = 1024;
   hk_device_grow_geometry_heap(&f.dev);
   CHECK(f.dev.heap_slot_size_B == 1024 * MIB && status[0] == 0);
   CHECK(one_message("the largest on this device"));
   CHECK(fake_bo_unref_calls == mq_unrefs + 1);
   CHECK(p_atomic_read(&mq_old0->refcnt) == 0);
   status[0] = 1024;
   hk_device_grow_geometry_heap(&f.dev);
   CHECK(f.dev.heap_slot_size_B == 1024 * MIB && status[0] == 0);
   CHECK(messages == 0);

   for (unsigned i = 0; i < HK_HEAP_SLOTS + 4; ++i)
      cmd_reset(&mq[i]);
   check_no_leases(&f.dev);
   free(mq);
   fixture_fini(&f);

   /* Multi-queue with all 8 slots initially allocated at 128 MiB (the Metro
    * Exodus EE failure mode): overflowing after all slots are allocated must
    * grow past 128 MiB up to heap_slot_max_B without clobbering any in-flight
    * leased slot's BO or rodata.heap_bo descriptor. */
   fixture_init(&f, AGX_CHIP_G17P, false);
   f.dev.heap_slot_size_B = HK_GEOMETRY_HEAP_SIZE_B;
   f.dev.heap_slot_max_B = 2048 * MIB;
   f.dev.rodata.heap_overflow = status;
   struct hk_cmd_buffer *mq_full = cmd_alloc_array(&f, HK_HEAP_SLOTS + 6);
   struct agx_bo *orig_bos[HK_HEAP_SLOTS];
   for (unsigned i = 0; i < HK_HEAP_SLOTS; ++i) {
      CHECK(hk_cmd_ensure_geometry_heap(&mq_full[i]));
      CHECK(mq_full[i].heap_slot == i && f.dev.heap_slot_bytes[i] == 128 * MIB);
      CHECK(f.dev.heap_leases[i] == 1);
      orig_bos[i] = f.dev.heap_slots[i];
      CHECK(fixture_heap_desc(&f, i)->base == orig_bos[i]->va->addr);
      CHECK(fixture_heap_desc(&f, i)->size == 128 * MIB);
   }

   /* All 8 slots allocated at 128 MiB: overflow grows to 256 MiB. */
   status[3] = 128;
   messages = 0;
   hk_device_grow_geometry_heap(&f.dev);
   CHECK(f.dev.heap_slot_size_B == 256 * MIB && status[3] == 0);
   CHECK(one_message("get 256 MiB"));

   /* While all 8 slots remain leased (in flight), recording another CB must
    * not resize or unref any slot or touch any rodata.heap_bo entry. */
   const uint32_t unrefs_before = fake_bo_unref_calls;
   struct hk_cmd_buffer *extra0 = &mq_full[HK_HEAP_SLOTS];
   CHECK(hk_cmd_ensure_geometry_heap(extra0));
   CHECK(extra0->heap_slot == 0 && f.dev.heap_leases[0] == 2);
   CHECK(fake_bo_unref_calls == unrefs_before);
   for (unsigned s = 0; s < HK_HEAP_SLOTS; ++s) {
      CHECK(f.dev.heap_slots[s] == orig_bos[s]);
      CHECK(f.dev.heap_slot_bytes[s] == 128 * MIB);
      CHECK(fixture_heap_desc(&f, s)->base == orig_bos[s]->va->addr);
      CHECK(fixture_heap_desc(&f, s)->size == 128 * MIB);
   }

   /* Resetting mq_full[0] while extra0 still holds slot 0 keeps slot 0 leased
    * (refcount 2 -> 1), so slot 0 still cannot be resized. */
   cmd_reset(&mq_full[0]);
   CHECK(f.dev.heap_leases[0] == 1);
   f.dev.heap_next_slot = 0;
   struct hk_cmd_buffer *extra1 = &mq_full[HK_HEAP_SLOTS + 1];
   CHECK(hk_cmd_ensure_geometry_heap(extra1));
   CHECK(extra1->heap_slot == 0 && f.dev.heap_leases[0] == 2);
   CHECK(f.dev.heap_slots[0] == orig_bos[0]);
   CHECK(fixture_heap_desc(&f, 0)->base == orig_bos[0]->va->addr);
   CHECK(fixture_heap_desc(&f, 0)->size == 128 * MIB);
   CHECK(fake_bo_unref_calls == unrefs_before);

   /* Resetting mq_full[2] drops slot 2's lease count to 0 while slots 0, 1,
    * 3..7 stay leased. The next CB skips leased slots and resizes idle slot 2
    * to 256 MiB without disturbing any other slot or synchronously unmapping
    * orig_bos[2]. */
   cmd_reset(&mq_full[2]);
   CHECK(f.dev.heap_leases[2] == 0);
   struct hk_cmd_buffer *grown0 = &mq_full[HK_HEAP_SLOTS + 2];
   CHECK(hk_cmd_ensure_geometry_heap(grown0));
   CHECK(grown0->heap_slot == 2);
   CHECK(f.dev.heap_leases[2] == 1);
   CHECK(f.dev.heap_slots[2] != orig_bos[2]);
   CHECK(f.dev.heap_slot_bytes[2] == 256 * MIB);
   CHECK(fixture_heap_desc(&f, 2)->base == f.dev.heap_slots[2]->va->addr);
   CHECK(fixture_heap_desc(&f, 2)->size == 256 * MIB);
   CHECK(fake_bo_unref_calls == unrefs_before);
   CHECK(p_atomic_read(&orig_bos[2]->refcnt) == 1);
   for (unsigned s = 0; s < HK_HEAP_SLOTS; ++s) {
      if (s == 2)
         continue;
      CHECK(f.dev.heap_slots[s] == orig_bos[s]);
      CHECK(f.dev.heap_slot_bytes[s] == 128 * MIB);
      CHECK(fixture_heap_desc(&f, s)->base == orig_bos[s]->va->addr);
      CHECK(fixture_heap_desc(&f, s)->size == 128 * MIB);
   }

   /* Subsequent CB prefers the already-resized 256 MiB slot 2 over leased
    * 128 MiB slots. */
   struct hk_cmd_buffer *grown1 = &mq_full[HK_HEAP_SLOTS + 3];
   CHECK(hk_cmd_ensure_geometry_heap(grown1));
   CHECK(grown1->heap_slot == 2 && f.dev.heap_leases[2] == 2);

   /* OOM while attempting to resize an idle 128 MiB slot keeps its old BO and
    * descriptor intact and falls back to the already-grown 256 MiB slot 2. */
   cmd_reset(&mq_full[1]);
   CHECK(f.dev.heap_leases[1] == 0);
   f.dev.heap_next_slot = 1;
   fail_create_on_call = -1;
   struct hk_cmd_buffer *oom_cb = &mq_full[HK_HEAP_SLOTS + 4];
   CHECK(hk_cmd_ensure_geometry_heap(oom_cb));
   CHECK(oom_cb->heap_slot == 2 && f.dev.heap_slot_bytes[2] == 256 * MIB);
   CHECK(f.dev.heap_slots[1] == orig_bos[1]);
   CHECK(f.dev.heap_slot_bytes[1] == 128 * MIB);
   CHECK(fixture_heap_desc(&f, 1)->base == orig_bos[1]->va->addr);
   CHECK(fixture_heap_desc(&f, 1)->size == 128 * MIB);
   fail_create_on_call = 0;

   /* On a lost device / VM error, idle undersized slot 1 must not be resized or
    * unreferenced; selection prefers already-grown 256 MiB slot 2 instead. */
   int32_t vm_err = 1;
   f.dev.vm_status_mirror.word = &vm_err;
   f.dev.heap_next_slot = 1;
   const uint32_t unrefs_lost = fake_bo_unref_calls;
   struct hk_cmd_buffer *lost_cb = &mq_full[HK_HEAP_SLOTS + 5];
   CHECK(hk_cmd_ensure_geometry_heap(lost_cb));
   CHECK(lost_cb->heap_slot == 2 && f.dev.heap_slot_bytes[2] == 256 * MIB);
   CHECK(f.dev.heap_slots[1] == orig_bos[1] &&
         f.dev.heap_slot_bytes[1] == 128 * MIB &&
         fake_bo_unref_calls == unrefs_lost);
   f.dev.vm_status_mirror.word = NULL;

   /* Continue growing 256 -> 512 -> 1024 -> 2048 MiB on multi-queue, resizing
    * idle slot 1 directly to 2048 MiB, then cap honestly at 2048 MiB. */
   status[2] = 256;
   hk_device_grow_geometry_heap(&f.dev);
   CHECK(f.dev.heap_slot_size_B == 512 * MIB && one_message("get 512 MiB"));
   status[2] = 512;
   hk_device_grow_geometry_heap(&f.dev);
   CHECK(f.dev.heap_slot_size_B == 1024 * MIB && one_message("get 1024 MiB"));
   status[2] = 1024;
   hk_device_grow_geometry_heap(&f.dev);
   CHECK(f.dev.heap_slot_size_B == 2048 * MIB && one_message("get 2048 MiB"));

   f.dev.heap_next_slot = 1;
   cmd_reset(lost_cb);
   CHECK(hk_cmd_ensure_geometry_heap(lost_cb));
   CHECK(lost_cb->heap_slot == 1 &&
         f.dev.heap_slot_bytes[1] == 2048 * MIB &&
         fixture_heap_desc(&f, 1)->size == 2048 * MIB &&
         fixture_heap_desc(&f, 1)->base == f.dev.heap_slots[1]->va->addr);

   status[1] = 2048;
   hk_device_grow_geometry_heap(&f.dev);
   CHECK(f.dev.heap_slot_size_B == 2048 * MIB && status[1] == 0);
   CHECK(one_message("the largest on this device"));

   for (unsigned i = 0; i < HK_HEAP_SLOTS + 6; ++i)
      cmd_reset(&mq_full[i]);
   check_no_leases(&f.dev);
   free(mq_full);
   fixture_fini(&f);

   /* The cap scales with memory: 1/32, power of two, 128 MiB..2 GiB. */
   CHECK(hk_geometry_heap_max_size_B(0) == 128 * MIB);
   CHECK(hk_geometry_heap_max_size_B(1024 * MIB) == 128 * MIB);
   CHECK(hk_geometry_heap_max_size_B(8192 * MIB) == 256 * MIB);
   CHECK(hk_geometry_heap_max_size_B(16384 * MIB) == 512 * MIB);
   CHECK(hk_geometry_heap_max_size_B(36864 * MIB) == 1024 * MIB);
   CHECK(hk_geometry_heap_max_size_B(49152 * MIB) == 1024 * MIB);
   CHECK(hk_geometry_heap_max_size_B(262144 * MIB) == 2048 * MIB);
}

/* No report loses the device, however often it comes: a slot that grows, a
 * recording from before the growth, the cap, an index copy over the limit. */
static void
test_overflow_keeps_device(void)
{
   for (unsigned grows = 0; grows < 2; ++grows) {
      static struct test_fixture f;
      uint32_t status[HK_HEAP_SLOTS] = {0};
      uint32_t printf_map[2];
      int32_t vm_error = 0;
      fixture_init(&f, AGX_CHIP_G17P, grows);
      f.dev.heap_slot_size_B = HK_GEOMETRY_HEAP_SIZE_B;
      f.dev.heap_slot_max_B = 256 * MIB;
      f.dev.rodata.heap_overflow = status;
      f.dev.vm_status_mirror.word = &vm_error;
      u_printf_init(&f.dev.dev.printf, NULL, printf_map);

      struct hk_cmd_buffer *cmd = cmd_alloc(&f);
      CHECK(hk_cmd_ensure_geometry_heap(cmd));
      CHECK(cmd->heap_slot == 0 && f.dev.heap_slot_bytes[0] == 128 * MIB);

      lost_calls = 0;
      const uint32_t reports[] = {128, 128, 128, 256, 256,
                                  LIBAGX_HEAP_REPORT_SIZE};
      for (unsigned i = 0; i < ARRAY_SIZE(reports); ++i) {
         status[0] = reports[i];
         CHECK(hk_check_status(&f.dev.vk) == VK_SUCCESS);
         CHECK(status[0] == 0 && lost_calls == 0);
      }

      /* A real failure still does. */
      vm_error = -5;
      CHECK(hk_check_status(&f.dev.vk) == VK_ERROR_DEVICE_LOST);
      CHECK(lost_calls == 1);

      cmd_reset(cmd);
      free(cmd);
      u_printf_destroy(&f.dev.dev.printf);
      fixture_fini(&f);
   }
}

/* hk_device_grow_geometry_heap() clears per-slot overflow words with
 * p_atomic_cmpxchg(), which traps with SIGBUS on AArch64 write-combining
 * mappings. Verify hk_upload_rodata() maps heap_bo CPU write-back. */
static void
test_heap_rodata_writeback(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G18G,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      static struct test_fixture f;
      struct agx_bo sampler_bo = {0};
      struct agx_va sampler_va = {.addr = UINT64_C(0x200000000), .size_B = 4096};
      fixture_init(&f, chips[c], true);
      f.dev.rodata.heap_bo = NULL;
      sampler_bo.va = &sampler_va;
      f.dev.samplers.table.bo = &sampler_bo;

      reset_flush_recs();
      CHECK(hk_upload_rodata(&f.dev) == VK_SUCCESS);
      CHECK(f.dev.rodata.heap_bo != NULL);
      CHECK((f.dev.rodata.heap_bo->flags & AGX_BO_WRITEBACK) != 0);
      CHECK(f.dev.rodata.heap == f.dev.rodata.heap_bo->va->addr);
      CHECK(f.dev.rodata.heap_overflow_addr ==
            f.dev.rodata.heap + HK_HEAP_SLOTS * HK_HEAP_DESC_STRIDE_B);
      CHECK(f.dev.rodata.heap_overflow != NULL);
      const size_t heap_total_B =
         HK_HEAP_SLOTS * (HK_HEAP_DESC_STRIDE_B + sizeof(uint32_t));
      CHECK(p_atomic_read(&flush_rec_count) == 1);
      CHECK(flushed_exact(agx_bo_map(f.dev.rodata.heap_bo), heap_total_B));

      /* Lazy slot initialization must dc civac only that slot's 128B slice. */
      reset_flush_recs();
      CHECK(hk_device_ensure_geometry_heap(&f.dev) == VK_SUCCESS);
      CHECK(p_atomic_read(&flush_rec_count) == 1);
      CHECK(flushed_exact(agx_bo_map(f.dev.rodata.heap_bo),
                          HK_HEAP_DESC_STRIDE_B));
      agx_bo_unreference(&f.dev.dev, f.dev.heap_slots[0]);
      f.dev.heap_slots[0] = NULL;

      f.dev.heap_slot_size_B = HK_GEOMETRY_HEAP_SIZE_B;
      f.dev.heap_slot_max_B = 512 * MIB;
      f.dev.rodata.heap_overflow[0] = 128;
      hk_device_grow_geometry_heap(&f.dev);
      CHECK(f.dev.heap_slot_size_B == 256 * MIB);
      CHECK(f.dev.rodata.heap_overflow[0] == 0);

      agx_bo_unreference(&f.dev.dev, f.dev.rodata.heap_bo);
      agx_bo_unreference(&f.dev.dev, f.dev.rodata.indexed_heap_pointers_bo);
      agx_bo_unreference(&f.dev.dev, f.dev.rodata.bo);
      fixture_fini(&f);
   }
}

/* Exercise the full M5 (unpinned AGX_POSTGFX) ring-heap-slot recording path:
 * hk_queue_reset_heap() -> hk_cmd_buffer_end_graphics() ->
 * hk_dispatch_imm_writes() -> libagx_write_u32s() -> hk_dispatch_precomp_m5()
 * -> hk_cmd_buffer_get_cs_general() -> hk_sync_resolve_submit().
 *
 * A pure heap reset must preserve heap_reset_only across emission of its own
 * write helper so disjoint CDM work can overtake it; a separate post-graphics
 * command or non-heap immediate write joining the stream must still promote it
 * to a regular GFX|GFX_MEM post-graphics stream. */
enum m5_heap_reset_case {
   M5_HEAP_RESET_PURE,
   M5_HEAP_RESET_JOIN_NON_HEAP_WRITE,
   M5_HEAP_RESET_JOIN_POSTGFX_CMD,
};

static void
run_m5_heap_reset_recording_case(enum m5_heap_reset_case mode)
{
   static struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17S, true);
   f.dev.dev.params.features |= DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   f.dev.dev.params.num_clusters_total = 2;
   f.pdev.vk.properties.maxComputeSharedMemorySize = 32768;
   f.pdev.vk.properties.maxComputeWorkGroupInvocations = 1024;
   f.dev.rodata.heap = UINT64_C(0x10000000);
   f.dev.rodata.heap_overflow_addr =
      f.dev.rodata.heap + HK_HEAP_SLOTS * HK_HEAP_DESC_STRIDE_B;
   list_inithead(&f.pool.free_cs);

   struct agx_bo prog_bo = {0};
   prog_bo.dev = &f.dev.dev;
   p_atomic_set(&prog_bo.refcnt, 16);
   struct agx_precompiled_shader prog = {0};
   prog.bo = &prog_bo;
   prog.ptr = UINT64_C(0x100000003c0);
   prog.info.main_size = 64;
   prog.info.nr_gprs = 8;
   prog.info.agx3_staging_known = true;
   prog.b.workgroup = (struct agx_workgroup){32, 1, 1};
   f.dev.bg_eot.precomp[LIBAGX_WRITE_U32S] = &prog;
   f.dev.bg_eot.precomp[LIBAGX_WRITE_U32S_ORDERED] = &prog;

   struct hk_cmd_buffer *cmd = cmd_alloc(&f);
   list_inithead(&cmd->control_streams);
   cmd->large_bos = UTIL_DYNARRAY_INIT;

   static uint8_t streams_buf[HK_G17P_VDM_ROOT_SIZE + 4 * HK_M5_CDM_ROOT_SIZE];
   static uint8_t main_buf[4096];
   static uint8_t ioto_buf[4096];
   memset(streams_buf, 0, sizeof(streams_buf));
   memset(main_buf, 0, sizeof(main_buf));
   memset(ioto_buf, 0, sizeof(ioto_buf));

   cmd->uploader.streams.map = streams_buf;
   cmd->uploader.streams.capacity = sizeof(streams_buf);
   cmd->uploader.streams.base = UINT64_C(0x20000000);
   cmd->uploader.main.map = main_buf;
   cmd->uploader.main.capacity = sizeof(main_buf);
   cmd->uploader.main.base = UINT64_C(0x30000000);

   struct agx_va ioto_va = {
      .addr = UINT64_C(0x10000090000),
      .size_B = sizeof(ioto_buf),
   };
   struct agx_bo ioto_bo = {0};
   ioto_bo.dev = &f.dev.dev;
   ioto_bo.va = &ioto_va;
   ioto_bo.size = sizeof(ioto_buf);
   ioto_bo.flags = AGX_BO_HOST_PTR;
   ioto_bo._map = ioto_buf;
   cmd->ioto.bo = &ioto_bo;
   cmd->ioto.map = ioto_buf;
   cmd->ioto.base = ioto_va.addr;
   cmd->ioto.capacity = sizeof(ioto_buf);

   /* Begin a render pass using ring slot 0 (encoded heap_slot = 1) and queue
    * its geometry-heap reset onto post_gfx. */
   hk_sync_begin_rendering(cmd, false);
   struct hk_cs *r1 = hk_cs_create(cmd, false);
   CHECK(r1 != NULL);
   list_addtail(&r1->node, &cmd->control_streams);
   cmd->current_cs.gfx = r1;
   hk_sync_stream_created(cmd, r1, &cmd->current_cs.gfx, false);
   r1->stats.cmds = 1;
   hk_sync_heap_slot_used(cmd, 0);
   hk_queue_reset_heap(cmd, f.dev.rodata.heap);

   struct hk_cs *hr = cmd->current_cs.post_gfx;
   CHECK(hr != NULL && !vk_command_buffer_has_error(&cmd->vk));
   CHECK(hr->sync.heap_reset_only && hr->sync.kind == 0 &&
         hr->sync.heap_slot == 1);
   CHECK(cmd->sync.last_any[HK_SYNC_CDM] == NULL);

   if (mode == M5_HEAP_RESET_JOIN_NON_HEAP_WRITE) {
      hk_queue_write(cmd, UINT64_C(0x40000000), 1, true);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      CHECK(!hr->sync.heap_reset_only &&
            hr->sync.kind == (HK_SYNC_GFX | HK_SYNC_GFX_MEM) &&
            cmd->sync.last_any[HK_SYNC_CDM] == hr);
   } else if (mode == M5_HEAP_RESET_JOIN_POSTGFX_CMD) {
      uint64_t dummy_params = UINT64_C(0x40000000);
      hk_dispatch_precomp(cmd, agx_1d(1), AGX_BARRIER_ALL | AGX_POSTGFX,
                          LIBAGX_WRITE_U32S, &dummy_params,
                          sizeof(dummy_params));
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      CHECK(cmd->current_cs.post_gfx == hr && hr->stats.cmds == 1);
      CHECK(!hr->sync.heap_reset_only &&
            hr->sync.kind == (HK_SYNC_GFX | HK_SYNC_GFX_MEM) &&
            cmd->sync.last_any[HK_SYNC_CDM] == hr);
   }

   /* End graphics: triggers hk_cmd_buffer_end_compute_internal(&post_gfx) ->
    * hk_dispatch_imm_writes() -> libagx_write_u32s(AGX_POSTGFX) ->
    * hk_dispatch_precomp_m5() -> hk_cmd_buffer_get_cs_general(). */
   CHECK(hk_cmd_buffer_end_graphics(cmd));
   hk_sync_end_rendering(cmd, false);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   CHECK(cmd->current_cs.post_gfx == NULL);
   CHECK(hr->stats.calls == 0);

   struct hk_queue queue = {0};
   queue.sync.exact_prior = true;

   if (mode == M5_HEAP_RESET_PURE) {
      CHECK(hr->stats.cmds == 1);
      CHECK(hr->sync.heap_reset_only && hr->sync.kind == 0 &&
            hr->sync.heap_slot == 1);
      CHECK(cmd->sync.last_any[HK_SYNC_CDM] == NULL);
      CHECK(hk_sync_cs_is_deferrable_heap_reset(&queue, hr));
   } else {
      CHECK(hr->stats.cmds ==
            (mode == M5_HEAP_RESET_JOIN_POSTGFX_CMD ? 2u : 1u));
      CHECK(!hr->sync.heap_reset_only &&
            hr->sync.kind == (HK_SYNC_GFX | HK_SYNC_GFX_MEM));
      CHECK(cmd->sync.last_any[HK_SYNC_CDM] == hr);
      CHECK(!hk_sync_cs_is_deferrable_heap_reset(&queue, hr));
   }

   /* Record an independent CDM stream after the pass and resolve submission. */
   struct hk_cs *c1 = hk_cmd_buffer_get_cs(cmd, true);
   CHECK(c1 != NULL && !vk_command_buffer_has_error(&cmd->vk));
   c1->stats.cmds = 1;
   hk_cmd_buffer_end_compute(cmd);

   struct hk_cmd_buffer *cmds[] = {cmd};
   CHECK(hk_sync_resolve_submit(&queue, cmds, 1, false, false, 0, NULL));

   if (mode == M5_HEAP_RESET_PURE) {
      CHECK(c1->sync.resolved.index == 1 && hr->sync.resolved.index == 2);
      CHECK(hr->sync.resolved.barrier[HK_SYNC_VDM] == 1 &&
            hr->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);
      CHECK(queue.sync.last_heap_slot[0][HK_SYNC_CDM] == 2);
   } else {
      CHECK(hr->sync.resolved.index == 1 && c1->sync.resolved.index == 2);
      CHECK(queue.sync.last_heap_slot[0][HK_SYNC_CDM] == 1);
   }

   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &f.pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd->large_bos);
   util_dynarray_fini(&cmd->sync_pass_records);
   free(cmd);
   fixture_fini(&f);
}

static void
test_m5_heap_reset_recording_path(void)
{
   run_m5_heap_reset_recording_case(M5_HEAP_RESET_PURE);
   run_m5_heap_reset_recording_case(M5_HEAP_RESET_JOIN_NON_HEAP_WRITE);
   run_m5_heap_reset_recording_case(M5_HEAP_RESET_JOIN_POSTGFX_CMD);
}

/* Verify 128-byte descriptor stride isolation in dev->rodata.heap_bo:
 * - Each slot s sits at dev->rodata.heap + s * 128, and heap_overflow[] starts
 *   at HK_HEAP_SLOTS * 128.
 * - hk_queue_reset_heap() maps every slot's strided VA back to its own
 *   heap_overflow[s] word.
 * - Initializing or resizing slot 1 flushes ONLY [128, 256) and never touches
 *   sentinel data in neighbor slots 0 and 2 or in heap_overflow[]. */
static void
test_heap_desc_stride_isolation(void)
{
   static struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P, false);
   f.dev.heap_slot_size_B = HK_GEOMETRY_HEAP_SIZE_B;
   f.dev.heap_slot_max_B = 512 * MIB;
   list_inithead(&f.pool.free_cs);

   CHECK(HK_HEAP_DESC_STRIDE_B == 128u);
   CHECK(f.dev.rodata.heap_overflow_addr ==
         f.dev.rodata.heap + HK_HEAP_SLOTS * HK_HEAP_DESC_STRIDE_B);
   for (unsigned s = 0; s < HK_HEAP_SLOTS; ++s) {
      CHECK(hk_heap_desc_offset(s) == s * HK_HEAP_DESC_STRIDE_B);
      CHECK(hk_heap_desc_addr(&f.dev, s) ==
            f.dev.rodata.heap + (uint64_t)s * HK_HEAP_DESC_STRIDE_B);
   }

   /* Verify hk_queue_reset_heap() encodes the exact offset to heap_overflow[s]
    * for every slot 0..HK_HEAP_SLOTS-1. */
   static uint8_t stride_streams_buf[HK_HEAP_SLOTS * HK_M5_CDM_ROOT_SIZE * 2];
   memset(stride_streams_buf, 0, sizeof(stride_streams_buf));
   struct hk_cmd_buffer *rcmd = cmd_alloc(&f);
   list_inithead(&rcmd->control_streams);
   rcmd->large_bos = UTIL_DYNARRAY_INIT;
   rcmd->uploader.streams.map = stride_streams_buf;
   rcmd->uploader.streams.capacity = sizeof(stride_streams_buf);
   rcmd->uploader.streams.base = UINT64_C(0x20000000);
   for (unsigned s = 0; s < HK_HEAP_SLOTS; ++s) {
      rcmd->current_cs.post_gfx = NULL;
      rcmd->sync.pass_heap_slot = s + 1;
      const uint64_t desc_va = hk_heap_desc_addr(&f.dev, s);
      hk_queue_reset_heap(rcmd, desc_va);
      struct hk_cs *cs = rcmd->current_cs.post_gfx;
      CHECK(cs != NULL && cs->imm_writes.size == sizeof(struct libagx_imm_write));
      const struct libagx_imm_write *imm = cs->imm_writes.data;
      CHECK(imm->kind == LIBAGX_IMM_WRITE_HEAP_RESET);
      CHECK(imm->address == desc_va);
      CHECK(imm->address + imm->value ==
            f.dev.rodata.heap_overflow_addr + s * sizeof(uint32_t));
   }
   list_for_each_entry_safe(struct hk_cs, cs, &rcmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &f.pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&rcmd->large_bos);
   free(rcmd);

   /* Allocate slots 0, 1, 2. Stamp sentinel GPU fields into slots 0 and 2 and
    * heap_overflow[], then resize slot 1 and verify ONLY slot 1's 128B slice is
    * flushed and neighbor bytes are bit-for-bit untouched. */
   struct hk_cmd_buffer *cbs = cmd_alloc_array(&f, 3);
   for (unsigned i = 0; i < 3; ++i)
      CHECK(hk_cmd_ensure_geometry_heap(&cbs[i]) && cbs[i].heap_slot == i);

   fixture_heap_desc(&f, 0)->bottom = 0x11223344u;
   fixture_heap_desc(&f, 0)->large_demand = 0x55667788u;
   fixture_heap_desc(&f, 0)->refused = 0x1u;
   fixture_heap_desc(&f, 2)->bottom = 0x99aabbccu;
   fixture_heap_desc(&f, 2)->large_demand = 0xddeeff00u;
   fixture_heap_desc(&f, 2)->refused = 0x2u;
   uint8_t snap_slot0[HK_HEAP_DESC_STRIDE_B];
   uint8_t snap_slot2[HK_HEAP_DESC_STRIDE_B];
   memcpy(snap_slot0, f.rodata_map + hk_heap_desc_offset(0), sizeof(snap_slot0));
   memcpy(snap_slot2, f.rodata_map + hk_heap_desc_offset(2), sizeof(snap_slot2));
   f.dev.rodata.heap_overflow[0] = 0xdeadbeefu;

   f.dev.heap_slot_size_B = 256 * MIB;
   cmd_reset(&cbs[1]);
   f.dev.heap_next_slot = 1;
   reset_flush_recs();
   CHECK(hk_cmd_ensure_geometry_heap(&cbs[1]));
   CHECK(cbs[1].heap_slot == 1 && f.dev.heap_slot_bytes[1] == 256 * MIB);

   CHECK(p_atomic_read(&flush_rec_count) == 1);
   CHECK(flushed_exact(f.rodata_map + hk_heap_desc_offset(1),
                       HK_HEAP_DESC_STRIDE_B));
   CHECK(memcmp(f.rodata_map + hk_heap_desc_offset(0), snap_slot0,
                sizeof(snap_slot0)) == 0);
   CHECK(memcmp(f.rodata_map + hk_heap_desc_offset(2), snap_slot2,
                sizeof(snap_slot2)) == 0);
   CHECK(f.dev.rodata.heap_overflow[0] == 0xdeadbeefu);

   for (unsigned i = 0; i < 3; ++i)
      cmd_reset(&cbs[i]);
   free(cbs);
   fixture_fini(&f);
}

/* Reproduces the M5 Max multi-queue GPU VM page fault:
 * A slot's CPU lease count has dropped to 0 (e.g. after soft-fault recovery or
 * early CB reset where host quiesce drained only the submit worker), while the
 * GPU is still executing dev->heap_slot_users[slot] (or a submit thread holds
 * user->lock). Resize MUST refuse to touch that slot, MUST NOT treat GPU-busy
 * as OOM (so a later idle GPU-complete slot still resizes), and MUST succeed
 * once GPU progress passes user->point. */
static void
test_multiqueue_gpu_busy_refuses_resize(void)
{
   static struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P, false);
   fixture_add_queue(&f, 0, 0, MEDIUM, 0);
   fixture_add_queue(&f, 0, 1, MEDIUM, 0);
   f.dev.heap_slot_reuse_enabled = hk_device_has_single_heap_queue(&f.dev);
   CHECK(!f.dev.heap_slot_reuse_enabled);
   f.dev.heap_slot_size_B = HK_GEOMETRY_HEAP_SIZE_B;
   f.dev.heap_slot_max_B = 512 * MIB;

   struct hk_queue *q0 = &f.queues[0];
   struct hk_queue *q1 = &f.queues[1];
   q0->drm.timeline_value = 10;
   q0->drm.submitted_timeline_value = 10;
   q0->drm.signalled_value = 8;
   fake_syncobj_set(q0->drm.syncobj, 9, 0);

   q1->drm.timeline_value = 20;
   q1->drm.submitted_timeline_value = 20;
   q1->drm.signalled_value = 20;
   fake_syncobj_set(q1->drm.syncobj, 20, 0);

   /* Populate all 8 slots at 128 MiB, then reset slots 0, 1, 2 so their CPU
    * heap_leases drop to 0 while slots 3..7 stay leased. */
   struct hk_cmd_buffer *cbs = cmd_alloc_array(&f, HK_HEAP_SLOTS + 4);
   struct agx_bo *orig[HK_HEAP_SLOTS];
   for (unsigned i = 0; i < HK_HEAP_SLOTS; ++i) {
      CHECK(hk_cmd_ensure_geometry_heap(&cbs[i]) && cbs[i].heap_slot == i);
      orig[i] = f.dev.heap_slots[i];
   }
   cmd_reset(&cbs[0]);
   cmd_reset(&cbs[1]);
   cmd_reset(&cbs[2]);
   CHECK(f.dev.heap_leases[0] == 0 && f.dev.heap_leases[1] == 0 &&
         f.dev.heap_leases[2] == 0);

   /* Grow target size to 256 MiB. */
   f.dev.rodata.heap_overflow[0] = 128;
   hk_device_grow_geometry_heap(&f.dev);
   CHECK(f.dev.heap_slot_size_B == 256 * MIB);

   /* Slot 0: heap_leases[0] == 0, but GPU is at 9 < user->point (10).
    * Slot 1: heap_leases[1] == 0, and submit thread holds user->lock!
    * Slot 2: heap_leases[2] == 0, and q1 completed point 20 (GPU-idle). */
   f.dev.heap_slot_users[0].queue = q0;
   f.dev.heap_slot_users[0].point = 10;
   f.dev.heap_slot_users[1].queue = q1;
   f.dev.heap_slot_users[1].point = 20;
   simple_mtx_lock(&f.dev.heap_slot_users[1].lock);
   f.dev.heap_slot_users[2].queue = q1;
   f.dev.heap_slot_users[2].point = 20;

   const uint32_t unrefs_before = fake_bo_unref_calls;
   f.dev.heap_next_slot = 0;
   struct hk_cmd_buffer *probe = &cbs[HK_HEAP_SLOTS];
   CHECK(hk_cmd_ensure_geometry_heap(probe));

   /* Slots 0 (GPU busy) and 1 (lock busy) must be skipped untouched without
    * blocking or poisoning alloc_failed; slot 2 (GPU complete) is resized! */
   CHECK(probe->heap_slot == 2);
   CHECK(f.dev.heap_slots[0] == orig[0] && f.dev.heap_slot_bytes[0] == 128 * MIB);
   CHECK(fixture_heap_desc(&f, 0)->base == orig[0]->va->addr);
   CHECK(fixture_heap_desc(&f, 0)->size == 128 * MIB);
   CHECK(f.dev.heap_slot_users[0].queue == q0 &&
         f.dev.heap_slot_users[0].point == 10);
   CHECK(f.dev.heap_slots[1] == orig[1] && f.dev.heap_slot_bytes[1] == 128 * MIB);
   CHECK(fixture_heap_desc(&f, 1)->base == orig[1]->va->addr);
   CHECK(fixture_heap_desc(&f, 1)->size == 128 * MIB);
   CHECK(f.dev.heap_slots[2] != orig[2] && f.dev.heap_slot_bytes[2] == 256 * MIB);
   CHECK(fixture_heap_desc(&f, 2)->size == 256 * MIB);
   CHECK(f.dev.heap_slot_users[2].queue == NULL);
   CHECK(fake_bo_unref_calls == unrefs_before);

   /* Release user->lock on slot 1 while slot 0 is still GPU-incomplete:
    * slot 0 is still refused; slot 1 now resizes cleanly. */
   simple_mtx_unlock(&f.dev.heap_slot_users[1].lock);
   f.dev.heap_next_slot = 0;
   struct hk_cmd_buffer *probe2 = &cbs[HK_HEAP_SLOTS + 1];
   CHECK(hk_cmd_ensure_geometry_heap(probe2));
   CHECK(probe2->heap_slot == 1);
   CHECK(f.dev.heap_slots[0] == orig[0] && f.dev.heap_slot_bytes[0] == 128 * MIB);
   CHECK(f.dev.heap_slots[1] != orig[1] && f.dev.heap_slot_bytes[1] == 256 * MIB);
   CHECK(f.dev.heap_slot_users[1].queue == NULL);

   /* Even if every other slot is leased or busy, slot 0 must NOT be resized
    * while drmSyncobjQuery reports 9 < 10. */
   f.dev.heap_next_slot = 0;
   struct hk_cmd_buffer *probe3 = &cbs[HK_HEAP_SLOTS + 2];
   CHECK(hk_cmd_ensure_geometry_heap(probe3));
   CHECK(f.dev.heap_slots[0] == orig[0] && f.dev.heap_slot_bytes[0] == 128 * MIB);
   CHECK(probe3->heap_slot == 1); /* prefers already-grown 256 MiB slot 1 */

   /* Now advance q0's kernel completion to 10 (via drmSyncobjQuery): slot 0
    * becomes GPU-idle and resizes cleanly to 256 MiB. */
   fake_syncobj_set(q0->drm.syncobj, 10, 0);
   f.dev.heap_next_slot = 0;
   struct hk_cmd_buffer *probe4 = &cbs[HK_HEAP_SLOTS + 3];
   CHECK(hk_cmd_ensure_geometry_heap(probe4));
   CHECK(probe4->heap_slot == 0);
   CHECK(f.dev.heap_slots[0] != orig[0] && f.dev.heap_slot_bytes[0] == 256 * MIB);
   CHECK(fixture_heap_desc(&f, 0)->base == f.dev.heap_slots[0]->va->addr);
   CHECK(fixture_heap_desc(&f, 0)->size == 256 * MIB);
   CHECK(f.dev.heap_slot_users[0].queue == NULL);

   for (unsigned i = 0; i < HK_HEAP_SLOTS + 4; ++i)
      cmd_reset(&cbs[i]);
   check_no_leases(&f.dev);
   free(cbs);
   fixture_fini(&f);
}

/* Verify deferred BO retirement on dev->heap_retired_bos:
 * - Replaced BO stays alive/referenced across resize.
 * - Lazy reap waits until EVERY live backing queue passes its retirement-time
 *   timeline snapshot (and !hk_device_lost_or_vm_error(dev)).
 * - Remaining un-reaped retired BOs are freed in hk_device_finish_geometry_heaps()
 *   (called from hk_DestroyDevice() after all queues are finished). */
static void
test_deferred_bo_retirement(void)
{
   static struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P, false);
   fixture_add_queue(&f, 0, 0, MEDIUM, 0);
   fixture_add_queue(&f, 0, 1, MEDIUM, 0);
   f.dev.heap_slot_reuse_enabled = hk_device_has_single_heap_queue(&f.dev);
   CHECK(!f.dev.heap_slot_reuse_enabled);
   f.dev.heap_slot_size_B = HK_GEOMETRY_HEAP_SIZE_B;
   f.dev.heap_slot_max_B = 512 * MIB;

   struct hk_queue *q0 = &f.queues[0];
   struct hk_queue *q1 = &f.queues[1];
   q0->drm.timeline_value = 5;
   q0->drm.submitted_timeline_value = 5;
   q0->drm.signalled_value = 5;
   fake_syncobj_set(q0->drm.syncobj, 5, 0);

   /* q1 has in-flight work at timeline_value == 12 (completed only at 10). */
   q1->drm.timeline_value = 12;
   q1->drm.submitted_timeline_value = 12;
   q1->drm.signalled_value = 10;
   fake_syncobj_set(q1->drm.syncobj, 10, 0);

   struct hk_cmd_buffer *cmd = cmd_alloc(&f);
   CHECK(hk_cmd_ensure_geometry_heap(cmd) && cmd->heap_slot == 0);
   struct agx_bo *old0 = f.dev.heap_slots[0];
   f.dev.heap_slot_users[0].queue = q0;
   f.dev.heap_slot_users[0].point = 5;

   /* Grow to 256 MiB and resize idle, GPU-complete slot 0. */
   f.dev.rodata.heap_overflow[0] = 128;
   hk_device_grow_geometry_heap(&f.dev);
   CHECK(f.dev.heap_slot_size_B == 256 * MIB);
   cmd_reset(cmd);
   f.dev.heap_next_slot = 0;

   const uint32_t unrefs0 = fake_bo_unref_calls;
   CHECK(hk_cmd_ensure_geometry_heap(cmd) && cmd->heap_slot == 0);
   struct agx_bo *mid0 = f.dev.heap_slots[0];
   CHECK(mid0 != old0 && f.dev.heap_slot_bytes[0] == 256 * MIB);
   CHECK(fake_bo_unref_calls == unrefs0);
   CHECK(p_atomic_read(&old0->refcnt) == 1);
   CHECK(f.dev.heap_retired_bos != NULL);
   CHECK(f.dev.heap_retired_bos->bo == old0);
   CHECK(f.dev.heap_retired_bos->queue_count == 2);

   /* q0 passed 5, but q1 is still at 10 < 12 -> reap MUST keep old0 alive. */
   hk_device_reap_retired_heap_bos(&f.dev);
   CHECK(fake_bo_unref_calls == unrefs0);
   CHECK(p_atomic_read(&old0->refcnt) == 1);
   CHECK(f.dev.heap_retired_bos != NULL);

   /* Advance q1 to 12, but simulate VM error -> reap MUST still keep old0. */
   fake_syncobj_set(q1->drm.syncobj, 12, 0);
   int32_t vm_err = 1;
   f.dev.vm_status_mirror.word = &vm_err;
   hk_device_reap_retired_heap_bos(&f.dev);
   CHECK(fake_bo_unref_calls == unrefs0);
   CHECK(p_atomic_read(&old0->refcnt) == 1);
   f.dev.vm_status_mirror.word = NULL;

   /* Device healthy and both q0 (>= 5) and q1 (>= 12) passed -> reap frees old0! */
   hk_device_reap_retired_heap_bos(&f.dev);
   CHECK(fake_bo_unref_calls == unrefs0 + 1);
   CHECK(p_atomic_read(&old0->refcnt) == 0);
   CHECK(f.dev.heap_retired_bos == NULL);

   /* Grow again to 512 MiB with q1 busy at 20 (completed 15): mid0 stays
    * retired until hk_device_finish_geometry_heaps() (hk_DestroyDevice()). */
   q1->drm.timeline_value = 20;
   q1->drm.submitted_timeline_value = 20;
   fake_syncobj_set(q1->drm.syncobj, 15, 0);
   f.dev.rodata.heap_overflow[0] = 256;
   hk_device_grow_geometry_heap(&f.dev);
   CHECK(f.dev.heap_slot_size_B == 512 * MIB);
   cmd_reset(cmd);
   f.dev.heap_next_slot = 0;
   CHECK(hk_cmd_ensure_geometry_heap(cmd) && cmd->heap_slot == 0);
   struct agx_bo *final0 = f.dev.heap_slots[0];
   CHECK(final0 != mid0 && f.dev.heap_slot_bytes[0] == 512 * MIB);
   CHECK(p_atomic_read(&mid0->refcnt) == 1);
   CHECK(f.dev.heap_retired_bos != NULL && f.dev.heap_retired_bos->bo == mid0);
   cmd_reset(cmd);
   CHECK(p_atomic_read(&mid0->refcnt) == 1); /* q1 still at 15 < 20 */

   /* Mirror hk_DestroyDevice(): queues finish first, then geometry heaps drain
    * all active slots and remaining retired BOs cleanly. */
   fixture_clear_queues(&f);
   const uint32_t unrefs_pre_fini = fake_bo_unref_calls;
   hk_device_finish_geometry_heaps(&f.dev);
   CHECK(f.dev.heap_slots[0] == NULL);
   CHECK(f.dev.heap_retired_bos == NULL);
   CHECK(p_atomic_read(&final0->refcnt) == 0);
   CHECK(p_atomic_read(&mid0->refcnt) == 0);
   CHECK(fake_bo_unref_calls == unrefs_pre_fini + 2);

   free(cmd);
   fixture_fini(&f);
}

int
main(void)
{
   test_queue_topology_gating();
   test_sequential_reuse();
   test_concurrent_live_and_release();
   test_saturated_counterexample(0, true);
   test_saturated_counterexample(1, true);
   test_saturated_counterexample(7, true);
   test_saturated_counterexample(0, false);
   test_saturated_counterexample(1, false);
   test_saturated_counterexample(7, false);
   test_idle_trim(TEST_TRIM_HEALTHY);
   test_idle_trim(TEST_TRIM_VK_LOST);
   test_idle_trim(TEST_TRIM_VM_ERROR_MIRROR);
   test_multipass_wraparound_and_double_reset();
   test_oom_and_map_failure_cleanup();
   test_oom_rotates_across_allocated_slots();
   test_agx2_ring_and_growth();
   test_serialized_queue_shares_slot(false);
   test_serialized_queue_shares_slot(true);
   test_queue_serialized();
   test_serialized_tess_outputs();
   test_multithreaded_stress();
   test_overflow_keeps_device();
   test_overflow_grows_slots();
   test_heap_rodata_writeback();
   test_m5_heap_reset_recording_path();
   test_heap_desc_stride_isolation();
   test_multiqueue_gpu_busy_refuses_resize();
   test_deferred_bo_retirement();
   return 0;
}
