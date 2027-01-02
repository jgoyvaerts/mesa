/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * A submission that needs a decompression pass in front of or behind its
 * command buffers, while it is parked behind a timeline value (run under the
 * no-op DRM shim, one run per chip).
 *
 * The driver records that pass inside driver_submit, into a command buffer that
 * it uses again once the GPU is done with it. The runtime calls driver_submit
 * for a parked submission from vkSignalSemaphore, with the queue marked as
 * flushing. Nothing on the way may wait for the queue to stop flushing: only
 * the same thread can do that.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_query_pool.h"
#include "hk_queue.h"
#include "hk_render_pack.h"
#include "vk_drm_syncobj.h"
#include "vk_semaphore.h"

#undef NDEBUG
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <strings.h>
#include <unistd.h>
#include <xf86drm.h>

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
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

#define SIZE   256
#define FORMAT VK_FORMAT_R16G16B16A16_SFLOAT

static VkQueue queues[2];
static struct hk_queue *queue;
static VkCommandPool pool;

/* The submission waits for `gate`. The shim has no timelines, so this is what
 * the kernel would say about its value. */
static VkSemaphore gate, done;
static bool gate_open;

/* The shim gives every syncobj the same handle. */
int __wrap_drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle);
int
__wrap_drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle)
{
   static uint32_t last;
   *handle = p_atomic_inc_return(&last);
   return 0;
}

int __real_drmSyncobjTimelineWait(int fd, uint32_t *handles, uint64_t *points,
                                  unsigned num_handles, int64_t timeout_nsec,
                                  unsigned flags, uint32_t *first_signaled);
int __wrap_drmSyncobjTimelineWait(int fd, uint32_t *handles, uint64_t *points,
                                  unsigned num_handles, int64_t timeout_nsec,
                                  unsigned flags, uint32_t *first_signaled);
int
__wrap_drmSyncobjTimelineWait(int fd, uint32_t *handles, uint64_t *points,
                              unsigned num_handles, int64_t timeout_nsec,
                              unsigned flags, uint32_t *first_signaled)
{
   if (gate && !gate_open) {
      struct vk_sync *sync = &vk_semaphore_from_handle(gate)->permanent;
      for (unsigned i = 0; i < num_handles; ++i) {
         if (handles[i] == vk_sync_as_drm_syncobj(sync)->syncobj) {
            errno = ETIME;
            return -ETIME;
         }
      }
   }
   return __real_drmSyncobjTimelineWait(fd, handles, points, num_handles,
                                        timeout_nsec, flags, first_signaled);
}

static VkSemaphore
create_timeline(void)
{
   const VkSemaphoreTypeCreateInfo type = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
   };
   const VkSemaphoreCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
      .pNext = &type,
   };
   VkSemaphore sem;
   CHECK(PROC(CreateSemaphore)(device, &info, NULL, &sem) == VK_SUCCESS);
   return sem;
}

/* A colour target that is also a storage image: rendered compressed, and
 * decompressed when a submission makes it available to another queue. */
struct target {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
};

static struct target
create_target(void)
{
   struct target t;
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = FORMAT,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   CHECK(PROC(CreateImage)(device, &info, NULL, &t.image) == VK_SUCCESS);
   VkMemoryRequirements reqs;
   PROC(GetImageMemoryRequirements)(device, t.image, &reqs);
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = reqs.size,
      .memoryTypeIndex = ffs(reqs.memoryTypeBits) - 1,
   };
   CHECK(PROC(AllocateMemory)(device, &alloc, NULL, &t.memory) == VK_SUCCESS);
   CHECK(PROC(BindImageMemory)(device, t.image, t.memory, 0) == VK_SUCCESS);
   const VkImageViewCreateInfo view = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = t.image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = FORMAT,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   CHECK(PROC(CreateImageView)(device, &view, NULL, &t.view) == VK_SUCCESS);
   return t;
}

static void
destroy_target(struct target *t)
{
   PROC(DestroyImageView)(device, t->view, NULL);
   PROC(DestroyImage)(device, t->image, NULL);
   PROC(FreeMemory)(device, t->memory, NULL);
}

static VkCommandBuffer
record(const struct target *t)
{
   const VkCommandBufferAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(PROC(AllocateCommandBuffers)(device, &alloc, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &begin) == VK_SUCCESS);
   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = t->view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue.color.float32 = {0.25f, 0.5f, 0.75f, 1.0f},
   };
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   PROC(CmdBeginRendering)(cb, &info);
   PROC(CmdEndRendering)(cb);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   return cb;
}

static void
submit_cbs(const VkCommandBuffer *cbs, unsigned cb_count, uint64_t done_value,
           bool wait)
{
   const VkSemaphoreSubmitInfo wait_info = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = gate,
      .value = 1,
      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   const VkSemaphoreSubmitInfo signal_info = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = done,
      .value = done_value,
      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   VkCommandBufferSubmitInfo cb_infos[4];
   CHECK(cb_count <= ARRAY_SIZE(cb_infos));
   for (unsigned i = 0; i < cb_count; ++i) {
      cb_infos[i] = (VkCommandBufferSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
         .commandBuffer = cbs[i],
      };
   }
   const VkSubmitInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = wait,
      .pWaitSemaphoreInfos = &wait_info,
      .commandBufferInfoCount = cb_count,
      .pCommandBufferInfos = cb_infos,
      .signalSemaphoreInfoCount = 1,
      .pSignalSemaphoreInfos = &signal_info,
   };
   CHECK(PROC(QueueSubmit2)(queues[0], 1, &info, VK_NULL_HANDLE) == VK_SUCCESS);
}

static void
submit(VkCommandBuffer cb, uint64_t done_value, bool wait)
{
   submit_cbs(&cb, 1, done_value, wait);
}

static VkCommandBuffer
record_draw(const struct target *t)
{
   const VkCommandBufferAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(PROC(AllocateCommandBuffers)(device, &alloc, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &begin) == VK_SUCCESS);
   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = t->view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue.color.float32 = {0.25f, 0.5f, 0.75f, 1.0f},
   };
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   PROC(CmdBeginRendering)(cb, &info);
   const VkClearAttachment clear_att = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .colorAttachment = 0,
      .clearValue.color.float32 = {1.0f, 0.0f, 0.0f, 1.0f},
   };
   const VkClearRect clear_rect = {
      .rect = {{0, 0}, {SIZE / 2, SIZE / 2}},
      .baseArrayLayer = 0,
      .layerCount = 1,
   };
   PROC(CmdClearAttachments)(cb, 1, &clear_att, 1, &clear_rect);
   PROC(CmdEndRendering)(cb);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   return cb;
}

static VkCommandBuffer
record_pure_ts_qreset(VkQueryPool qpool)
{
   const VkCommandBufferAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(PROC(AllocateCommandBuffers)(device, &alloc, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &begin) == VK_SUCCESS);
   PROC(CmdResetQueryPool)(cb, qpool, 0, 4);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   return cb;
}

static unsigned
passes(void)
{
   return p_atomic_read(&dev->g17p_storage_decomp.stats.submit_prepends);
}

static unsigned
recordings(void)
{
   return util_dynarray_num_elements(&queue->g17p_storage.slots,
                                     struct hk_g17p_storage_prep_slot);
}

/* Only a hang gets here. */
static void
hung(int sig)
{
   static const char message[] =
      "FAIL vkSignalSemaphore waits for the queue that it is flushing\n";
   (void)!write(STDERR_FILENO, message, sizeof(message) - 1);
   _exit(1);
}

int
main(void)
{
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

   const float priorities[2] = {1.0f, 1.0f};
   const VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 2,
      .pQueuePriorities = priorities,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &f13,
      .timelineSemaphore = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f12,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_info,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);
   for (unsigned i = 0; i < ARRAY_SIZE(queues); ++i)
      PROC(GetDeviceQueue)(device, 0, i, &queues[i]);
   queue = container_of(vk_queue_from_handle(queues[0]), struct hk_queue, vk);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);
   gate = create_timeline();
   done = create_timeline();

   /* An image that is decompressed too often is not compressed any more, so
    * each submission gets its own. */
   struct target targets[3];
   for (unsigned i = 0; i < ARRAY_SIZE(targets); ++i)
      targets[i] = create_target();

   /* The second pass uses the recording of the first one again. */
   for (unsigned i = 0; i < 2; ++i) {
      submit(record(&targets[i]), i + 1, false);
      CHECK(passes() == i + 1);
      CHECK(recordings() == 1);
      CHECK(PROC(QueueWaitIdle)(queues[0]) == VK_SUCCESS);
   }

   /* So does the third one, inside vkSignalSemaphore. */
   submit(record(&targets[2]), 3, true);
   CHECK(p_atomic_read(&queue->vk.submit.deferred_count) == 1);
   CHECK(passes() == 2);

   signal(SIGALRM, hung);
   alarm(10);
   gate_open = true;
   const VkSemaphoreSignalInfo open = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
      .semaphore = gate,
      .value = 1,
   };
   CHECK(PROC(SignalSemaphore)(device, &open) == VK_SUCCESS);
   alarm(0);
   CHECK(p_atomic_read(&queue->vk.submit.deferred_count) == 0);
   CHECK(passes() == 3);
   CHECK(recordings() == 1);
   CHECK(PROC(QueueWaitIdle)(queues[0]) == VK_SUCCESS);

   /* End-to-end regression check for storage-wrapped effective_submit_flags:
    * 1) HAS_VDM must be preserved so hk_render_pack_runs() restores a stale
    *    render_pack.linked tail back to terminate (0). */
   struct target tail_target = create_target();
   VkCommandBuffer tail_cb = record_draw(&tail_target);
   struct hk_cmd_buffer *hk_tail = hk_cmd_buffer_from_handle(tail_cb);
   CHECK(hk_tail->submit_flags & HK_CMD_SUBMIT_HAS_VDM);
   CHECK(hk_tail->render_pack.terminate != NULL);
   CHECK(hk_render_pack_write_tail(dev->dev.chip, &hk_tail->render_pack,
                                   UINT64_C(0x100000)));
   CHECK(hk_tail->render_pack.linked == UINT64_C(0x100000));
   submit(tail_cb, 4, false);
   CHECK(passes() == 4);
   CHECK(hk_tail->render_pack.linked == 0);
   CHECK(PROC(QueueWaitIdle)(queues[0]) == VK_SUCCESS);

   /* 2) Negative check: a pure timestamp query reset CB alone IS host-elided
    *    (positive control proving host qreset is active), whereas the same CB
    *    paired with a storage-wrapped CB must NOT be host-elided
    *    (HAS_PURE_TS_QRESET cleared on storage-wrapped submits). */
   const VkQueryPoolCreateInfo qp_info = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_TIMESTAMP,
      .queryCount = 4,
   };
   VkQueryPool qpool;
   CHECK(PROC(CreateQueryPool)(device, &qp_info, NULL, &qpool) == VK_SUCCESS);
   VkCommandBuffer qreset_cb = record_pure_ts_qreset(qpool);
   struct hk_cmd_buffer *hk_qreset = hk_cmd_buffer_from_handle(qreset_cb);
   CHECK(hk_qreset->submit_flags & HK_CMD_SUBMIT_HAS_PURE_TS_QRESET);
   dev->dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   dev->host_qreset_enabled = hk_queue_host_qreset_supported(&dev->dev);
   CHECK(dev->host_qreset_enabled && dev->query_stamps.ready &&
         (dev->dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS));
   dev->host_qreset_stats = true;
   const uint64_t elided_before =
      p_atomic_read(&dev->host_qreset_counters.elided_cbs);
   submit(qreset_cb, 5, false);
   CHECK(passes() == 4);
   CHECK(p_atomic_read(&dev->host_qreset_counters.elided_cbs) ==
         elided_before + 1);
   CHECK(PROC(QueueWaitIdle)(queues[0]) == VK_SUCCESS);

   struct target qreset_target = create_target();
   VkCommandBuffer wrapped_pair[2] = {qreset_cb, record(&qreset_target)};
   submit_cbs(wrapped_pair, 2, 6, false);
   CHECK(passes() == 5);
   CHECK(p_atomic_read(&dev->host_qreset_counters.elided_cbs) ==
         elided_before + 1);
   CHECK(PROC(QueueWaitIdle)(queues[0]) == VK_SUCCESS);

   CHECK(PROC(DeviceWaitIdle)(device) == VK_SUCCESS);
   PROC(DestroyQueryPool)(device, qpool, NULL);
   destroy_target(&qreset_target);
   destroy_target(&tail_target);
   for (unsigned i = 0; i < ARRAY_SIZE(targets); ++i)
      destroy_target(&targets[i]);
   PROC(DestroySemaphore)(device, gate, NULL);
   gate = VK_NULL_HANDLE;
   PROC(DestroySemaphore)(device, done, NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   printf("OK\n");
   return 0;
}
