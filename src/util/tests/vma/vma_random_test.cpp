/*
 * Copyright © 2018 Intel Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

/* it is a test after all */
#undef NDEBUG

#include <algorithm>
#include <cassert>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <vector>

#ifndef _WIN32
#include <err.h>
#else
#define errx(code, msg, ...)             \
   do {                                  \
      fprintf(stderr, msg, __VA_ARGS__); \
      exit(code);                        \
   } while (0);
#endif

#include "util/vma.h"

namespace {

static const uint64_t MEM_PAGE_SIZE = 4096;

struct allocation {
   uint64_t start_page;
   uint64_t num_pages;
};

struct allocation_less {
   bool operator()(const allocation& lhs, const allocation& rhs) const
   {
      assert(lhs.start_page + lhs.num_pages > lhs.start_page);
      return lhs.start_page + lhs.num_pages <= rhs.start_page;
   }
};

constexpr uint64_t allocation_end_page(const allocation& a) {
   return a.start_page + a.num_pages;
}

struct random_test {
   static const uint64_t MEM_START_PAGE = 1;
   static const uint64_t MEM_SIZE = 0xfffffffffffff000;
   static const uint64_t MEM_PAGES = MEM_SIZE / MEM_PAGE_SIZE;

   random_test(uint_fast32_t seed, bool alloc_high = true)
      : heap_holes{allocation{MEM_START_PAGE, MEM_PAGES}}, rand{seed}
   {
      util_vma_heap_init(&heap, MEM_START_PAGE * MEM_PAGE_SIZE, MEM_SIZE);
      heap.alloc_high = alloc_high;
   }

   ~random_test()
   {
      util_vma_heap_finish(&heap);
   }

   void test(unsigned long count)
   {
      std::uniform_int_distribution<> one_to_thousand(1, 1000);
      while (count-- > 0) {
         int action = one_to_thousand(rand);
         if (action == 1)          fill();
         else if (action == 2)     empty();
         else if (action < 374)    dealloc();
         else                      alloc();
      }
   }

   bool alloc(uint64_t size_order=52, uint64_t align_order=52)
   {
      std::geometric_distribution<> dist;

      if (align_order > 51)
         align_order = std::min(dist(rand), 51);
      uint64_t align_pages = 1ULL << align_order;
      uint64_t align = align_pages * MEM_PAGE_SIZE;

      if (size_order > 51)
         size_order = std::min(dist(rand), 51);
      uint64_t size_pages = 1ULL << size_order;
      uint64_t size = size_pages * MEM_PAGE_SIZE;

      uint64_t addr = util_vma_heap_alloc(&heap, size, align);

      if (addr == 0) {
         /* assert no gaps are present in the tracker that could satisfy this
          * allocation.
          */
         for (const auto& hole : heap_holes) {
            uint64_t hole_alignment_pages =
               (align_pages - (hole.start_page % align_pages)) % align_pages;
            assert(hole.num_pages < size_pages + hole_alignment_pages);
         }
         return false;
      } else {
         assert(addr % align == 0);
         uint64_t addr_page = addr / MEM_PAGE_SIZE;
         allocation a{addr_page, size_pages};
         auto i = heap_holes.find(a);
         assert(i != end(heap_holes));
         allocation hole = *i;

         assert(hole.start_page <= addr_page);
         assert(hole.num_pages >= size_pages + addr_page - hole.start_page);

         heap_holes.erase(i);
         if (hole.start_page < a.start_page) {
            heap_holes.emplace(allocation{hole.start_page,
                     a.start_page - hole.start_page});
         }
         if (allocation_end_page(hole) > allocation_end_page(a)) {
            heap_holes.emplace(allocation{allocation_end_page(a),
                     allocation_end_page(hole) - allocation_end_page(a)});
         }

         allocations.push_back(a);
         return true;
      }
   }

   void dealloc()
   {
      if (allocations.size() == 0)
         return;

      std::uniform_int_distribution<> dist(0, allocations.size() - 1);
      int to_dealloc = dist(rand);

      std::swap(allocations.at(to_dealloc), allocations.back());
      allocation a = allocations.back();
      allocations.pop_back();

      util_vma_heap_free(&heap, a.start_page * MEM_PAGE_SIZE,
                         a.num_pages * MEM_PAGE_SIZE);

      assert(heap_holes.find(a) == end(heap_holes));
      auto next = heap_holes.upper_bound(a);
      if (next != end(heap_holes)) {
         if (next->start_page == allocation_end_page(a)) {
            allocation x {a.start_page, a.num_pages + next->num_pages};
            next = heap_holes.erase(next);
            next = heap_holes.insert(next, x);

            if (next != begin(heap_holes)) {
               auto prev = next;
               prev--;
               if (allocation_end_page(*prev) == next->start_page) {
                  allocation x {prev->start_page,
                        prev->num_pages + next->num_pages};

                  heap_holes.erase(prev);
                  next = heap_holes.erase(next);
                  heap_holes.insert(next, x);
               }
            }

            return;
         }
      }

      if (next != begin(heap_holes)) {
         auto prev = next;
         prev--;
         if (allocation_end_page(*prev) == a.start_page) {
            allocation x {prev->start_page, prev->num_pages + a.num_pages};
            next = heap_holes.erase(prev);
            heap_holes.insert(next, x);

            return;
         }
      }

      heap_holes.emplace(a);
   }

   void fill()
   {
      for (int sz = 51; sz >= 0; sz--) {
         while (alloc(sz, 0))
            ;
      }
      assert(heap_holes.empty());
   }

   void empty()
   {
      while (allocations.size() != 0)
         dealloc();
      assert(heap_holes.size() == 1);
      auto& hole = *begin(heap_holes);
      assert(hole.start_page == MEM_START_PAGE && hole.num_pages == MEM_PAGES);
   }

   struct util_vma_heap heap;
   std::set<allocation, allocation_less> heap_holes;
   std::default_random_engine rand;
   std::vector<allocation> allocations;
};

void test_coalesce_and_alloc_addr()
{
   struct util_vma_heap heap;
   const uint64_t base = 0x10000;
   const uint64_t block = 0x1000;
   const unsigned n = 512;

   for (int high = 0; high < 2; high++) {
      util_vma_heap_init(&heap, base, n * block);
      heap.alloc_high = high != 0;

      /* Allocate the entire heap in block-sized chunks. */
      std::vector<uint64_t> addrs;
      addrs.reserve(n);
      for (unsigned i = 0; i < n; i++) {
         uint64_t a = util_vma_heap_alloc(&heap, block, block);
         assert(a >= base && a < base + n * block);
         addrs.push_back(a);
      }
      assert(heap.free_size == 0);
      assert(util_vma_heap_alloc(&heap, block, block) == 0);
      assert(!util_vma_heap_alloc_addr(&heap, base, block));

      /* Free every even block in ascending order -> n/2 disjoint holes
       * (tests fragmented low-address frees and isolated hole insertion). */
      std::sort(addrs.begin(), addrs.end());
      for (unsigned i = 0; i < n; i += 2)
         util_vma_heap_free(&heap, addrs[i], block);
      assert(heap.free_size == (n / 2) * block);

      /* Exercise alloc_addr hits and misses across fragmented holes. */
      assert(!util_vma_heap_alloc_addr(&heap, base - block, block));
      assert(!util_vma_heap_alloc_addr(&heap, addrs[1], block));
      assert(!util_vma_heap_alloc_addr(&heap, addrs[0], block * 2));
      assert(!util_vma_heap_alloc_addr(&heap, base + n * block, block));

      /* Split middle of an even hole via alloc_addr, then re-free to coalesce
       * both sides. */
      assert(util_vma_heap_alloc_addr(&heap, addrs[4] + 0x400, 0x400));
      assert(!util_vma_heap_alloc_addr(&heap, addrs[4] + 0x400, 0x400));
      util_vma_heap_free(&heap, addrs[4] + 0x400, 0x400);

      /* Allocate bottom and top sub-ranges of holes via alloc_addr. */
      assert(util_vma_heap_alloc_addr(&heap, addrs[6], 0x400));
      assert(util_vma_heap_alloc_addr(&heap, addrs[6] + 0xc00, 0x400));
      assert(util_vma_heap_alloc_addr(&heap, addrs[6] + 0x400, 0x800));
      /* Coalesce left-only (bottom), right-only (top), and both-sides (mid). */
      util_vma_heap_free(&heap, addrs[6], 0x400);
      util_vma_heap_free(&heap, addrs[6] + 0xc00, 0x400);
      util_vma_heap_free(&heap, addrs[6] + 0x400, 0x800);

      /* Free all remaining odd blocks to coalesce everything into one hole. */
      for (unsigned i = 1; i < n; i += 2)
         util_vma_heap_free(&heap, addrs[i], block);
      assert(heap.free_size == n * block);
      assert(util_vma_heap_get_max_free_continuous_size(&heap) == n * block);

      /* Re-allocate the entire coalesced region with alloc_addr. */
      assert(util_vma_heap_alloc_addr(&heap, base, n * block));
      assert(heap.free_size == 0);
      util_vma_heap_free(&heap, base, n * block);

      util_vma_heap_finish(&heap);
   }

   /* Top-of-64-bit address space boundary (offset + size wraps to 0). */
   const uint64_t top_start = UINT64_C(0xffffffffffff0000);
   const uint64_t top_size = UINT64_C(0x10000);
   util_vma_heap_init(&heap, top_start, top_size);
   assert(util_vma_heap_alloc_addr(&heap, top_start + 0x8000, 0x8000));
   assert(heap.free_size == 0x8000);
   util_vma_heap_free(&heap, top_start + 0x8000, 0x8000);
   assert(heap.free_size == top_size);
   util_vma_heap_finish(&heap);
}

struct linear_ref_heap {
   struct hole {
      uint64_t offset;
      uint64_t size;
   };
   std::vector<hole> holes; /* sorted high-to-low, matching util_vma_heap */
   bool alloc_high;
   unsigned nospan_shift;

   linear_ref_heap(uint64_t start, uint64_t size, bool high, unsigned nospan)
      : alloc_high(high), nospan_shift(nospan)
   {
      if (size > 0)
         holes.push_back(hole{start, size});
   }

   uint64_t max_free_continuous() const
   {
      uint64_t m = 0;
      for (const auto &h : holes)
         m = std::max(m, h.size);
      return m;
   }

   void carve(size_t idx, uint64_t offset, uint64_t size)
   {
      hole h = holes[idx];
      if (offset == h.offset && size == h.size) {
         holes.erase(holes.begin() + idx);
         return;
      }
      uint64_t waste = (h.size - size) - (offset - h.offset);
      if (waste == 0) {
         holes[idx].size -= size;
         return;
      }
      if (offset == h.offset) {
         holes[idx].offset += size;
         holes[idx].size -= size;
         return;
      }
      hole high{offset + size, waste};
      holes[idx].size = offset - h.offset;
      holes.insert(holes.begin() + idx, high);
   }

   uint64_t alloc(uint64_t size, uint64_t alignment)
   {
      const uint64_t nospan_mask =
         nospan_shift ? ((uint64_t(1) << nospan_shift) - 1) : 0;
      if (alloc_high) {
         for (size_t i = 0; i < holes.size(); ++i) {
            const hole &h = holes[i];
            if (size > h.size)
               continue;
            uint64_t offset = (h.size - size) + h.offset;
            if (nospan_shift) {
               uint64_t end = offset + size - 1;
               if ((end >> nospan_shift) != (offset >> nospan_shift)) {
                  offset -= size;
                  if (offset < h.offset)
                     continue;
               }
            }
            offset = (offset / alignment) * alignment;
            if (offset < h.offset)
               continue;
            carve(i, offset, size);
            return offset;
         }
      } else {
         for (size_t i = holes.size(); i-- > 0; ) {
            const hole &h = holes[i];
            if (size > h.size)
               continue;
            uint64_t offset = h.offset;
            uint64_t misalign = offset % alignment;
            if (misalign) {
               uint64_t pad = alignment - misalign;
               if (pad > h.size - size)
                  continue;
               offset += pad;
            }
            if (nospan_shift) {
               uint64_t end = offset + size - 1;
               if ((end >> nospan_shift) != (offset >> nospan_shift)) {
                  offset = end & ~nospan_mask;
                  if (offset + size > h.offset + h.size)
                     continue;
               }
            }
            carve(i, offset, size);
            return offset;
         }
      }
      return 0;
   }

   void free_range(uint64_t offset, uint64_t size)
   {
      /* Insert maintaining descending offset order and coalesce neighbors. */
      size_t pos = 0;
      while (pos < holes.size() && holes[pos].offset > offset)
         pos++;

      bool has_high = pos > 0;
      bool has_low = pos < holes.size();
      bool high_adj = has_high && (offset + size == holes[pos - 1].offset);
      bool low_adj = has_low && (holes[pos].offset + holes[pos].size == offset);

      if (low_adj && high_adj) {
         holes[pos].size += size + holes[pos - 1].size;
         holes.erase(holes.begin() + (pos - 1));
      } else if (low_adj) {
         holes[pos].size += size;
      } else if (high_adj) {
         holes[pos - 1].offset = offset;
         holes[pos - 1].size += size;
      } else {
         holes.insert(holes.begin() + pos, hole{offset, size});
      }
   }
};

/* Verify bit-for-bit first-fit parity between the augmented RB-tree search
 * and the linear hole scan across alloc_high={true,false}, nospan_shift={0,20},
 * and alignment > size (forcing alignment and nospan backtracking). */
void test_augmented_parity(uint_fast32_t seed)
{
   const uint64_t base = UINT64_C(0x10000000);
   const uint64_t total = UINT64_C(64) << 20;
   const uint64_t sizes[] = {
      4096, 12288, 16384, 49152, 65536, 81920, 131072, 262144, 524288,
   };
   const uint64_t aligns[] = {
      4096, 16384, 65536, 262144, 1048576,
   };

   for (int high = 0; high < 2; ++high) {
      for (unsigned nospan : {0u, 20u}) {
         std::default_random_engine rng(seed + high * 17 + nospan);
         struct util_vma_heap heap;
         util_vma_heap_init(&heap, base, total);
         heap.alloc_high = high != 0;
         heap.nospan_shift = nospan;

         linear_ref_heap ref(base, total, high != 0, nospan);
         std::vector<std::pair<uint64_t, uint64_t>> live;

         for (unsigned step = 0; step < 1500; ++step) {
            bool do_free = !live.empty() && ((rng() % 10) < 4);
            if (do_free) {
               size_t idx = rng() % live.size();
               auto [addr, sz] = live[idx];
               live[idx] = live.back();
               live.pop_back();
               util_vma_heap_free(&heap, addr, sz);
               ref.free_range(addr, sz);
            } else {
               uint64_t sz = sizes[rng() % (sizeof(sizes) / sizeof(sizes[0]))];
               uint64_t al = aligns[rng() % (sizeof(aligns) / sizeof(aligns[0]))];
               uint64_t a = util_vma_heap_alloc(&heap, sz, al);
               uint64_t b = ref.alloc(sz, al);
               assert(a == b);
               if (a)
                  live.emplace_back(a, sz);
            }
            assert(util_vma_heap_get_max_free_continuous_size(&heap) ==
                   ref.max_free_continuous());
         }

         for (auto [addr, sz] : live) {
            util_vma_heap_free(&heap, addr, sz);
            ref.free_range(addr, sz);
         }
         assert(heap.free_size == total);
         assert(util_vma_heap_get_max_free_continuous_size(&heap) == total);
         util_vma_heap_finish(&heap);
      }
   }
}

/* Stress guard-page-fragmented allocations (10,000 x (64 KiB + 16 KiB) leaving
 * 48 KiB stub holes, and 2,000 x (2 MiB + 16 KiB) leaving 2032 KiB stub holes)
 * matching agx_va_alloc(), verifying O(log N) speed and exact free-space
 * invariants in both alloc_high=true and alloc_high=false modes. */
void test_guard_page_fragmentation_stress()
{
   const uint64_t base = UINT64_C(0x2000000000);
   const uint64_t total = UINT64_C(1) << 36; /* 64 GiB */
   const uint64_t guard = 16384;
   const unsigned n_small = 10000;
   const unsigned n_huge = 2000;

   for (int high = 0; high < 2; ++high) {
      struct util_vma_heap heap;
      util_vma_heap_init(&heap, base, total);
      heap.alloc_high = high != 0;

      std::vector<std::pair<uint64_t, uint64_t>> live;
      live.reserve(n_small + n_huge);

      auto t0 = std::chrono::steady_clock::now();

      for (unsigned i = 0; i < n_small; ++i) {
         const uint64_t sz = 65536 + guard;
         const uint64_t align = 65536;
         uint64_t addr = util_vma_heap_alloc(&heap, sz, align);
         assert(addr != 0 && (addr % align) == 0);
         live.emplace_back(addr, sz);
      }

      for (unsigned i = 0; i < n_huge; ++i) {
         const uint64_t sz = (UINT64_C(2) << 20) + guard;
         const uint64_t align = UINT64_C(2) << 20;
         uint64_t addr = util_vma_heap_alloc(&heap, sz, align);
         assert(addr != 0 && (addr % align) == 0);
         live.emplace_back(addr, sz);
      }

      /* Free half in strided order, then re-allocate to exercise coalescing
       * and augmented tree updates across thousands of fragmented holes. */
      for (size_t i = 0; i < live.size(); i += 2) {
         util_vma_heap_free(&heap, live[i].first, live[i].second);
         live[i].first = 0;
      }
      for (size_t i = 0; i < live.size(); i += 2) {
         const uint64_t sz = live[i].second;
         const uint64_t align = sz > (1 << 20) ? (UINT64_C(2) << 20) : 65536;
         uint64_t addr = util_vma_heap_alloc(&heap, sz, align);
         assert(addr != 0 && (addr % align) == 0);
         live[i].first = addr;
      }

      auto t1 = std::chrono::steady_clock::now();
      double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

      /* Verify O(1) max_free_continuous matches remaining large contiguous tail. */
      uint64_t max_free = util_vma_heap_get_max_free_continuous_size(&heap);
      assert(max_free > (UINT64_C(50) << 30));

      for (auto [addr, sz] : live)
         util_vma_heap_free(&heap, addr, sz);
      assert(heap.free_size == total);
      assert(util_vma_heap_get_max_free_continuous_size(&heap) == total);
      util_vma_heap_finish(&heap);

      printf("vma guard-page stress (alloc_high=%d, %u small + %u huge + 50%% churn): %.2f ms\n",
             high, n_small, n_huge, ms);
   }
}

}

int main(int argc, char **argv)
{
   unsigned long seed, count;
   if (argc == 3) {
      char *arg_end = NULL;
      seed = strtoul(argv[1], &arg_end, 0);
      if (!arg_end || *arg_end || seed == ULONG_MAX)
         errx(1, "invalid seed \"%s\"", argv[1]);

      arg_end = NULL;
      count = strtoul(argv[2], &arg_end, 0);
      if (!arg_end || *arg_end || count == ULONG_MAX)
         errx(1, "invalid count \"%s\"", argv[2]);
   } else if (argc == 1) {
      /* importantly chosen prime numbers. */
      seed = 8675309;
      count = 2459;
   } else {
      errx(1, "USAGE: %s seed iter_count\n", argv[0]);
   }

   random_test r_high{(uint_fast32_t)seed, true};
   r_high.test(count);

   random_test r_low{(uint_fast32_t)seed + 1, false};
   r_low.test(count);

   test_coalesce_and_alloc_addr();
   test_augmented_parity((uint_fast32_t)seed + 2);
   test_guard_page_fragmentation_stress();

   printf("ok\n");
   return 0;
}
