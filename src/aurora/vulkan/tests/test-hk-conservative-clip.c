/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Conservative overestimate rasterization draws every pixel that the part of a
 * triangle inside its clip distances touches, and the fragment shader still
 * reads the interpolated gl_ClipDistance (issue #3623).
 *
 * The conservative geometry shader runs on the CPU. The strip it emits is then
 * clipped by the clip distances it leaves to the hardware and sampled at pixel
 * centres. The result is compared with the exact clipped triangle.
 *
 * No triangle of the strip may go on outside of the framebuffer. Those at a cut
 * corner are about a pixel wide, and the hardware interpolates up to 4 pixels
 * off in them if they are tens of thousands of pixels long (issue #4143).
 */

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gallium/include/pipe/p_defines.h"
#include "hk_device.h"
#include "hk_shader.h"

static VkResult capture_meta_shader(struct hk_device *dev,
                                    const struct hk_internal_key *input,
                                    const struct poly_passthrough_gs_key *gs,
                                    struct hk_api_shader **out);
#define hk_compile_meta_shader capture_meta_shader
#include "../hk_cmd_draw.c"
#undef hk_compile_meta_shader

#include "hk_nir_eval_test.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);          \
         abort();                                                              \
      }                                                                        \
   } while (0)

/* The size of the framebuffer, and of the viewport in most tests. */
#define VIEW     64
#define MAX_CLIP 8

static VkViewport viewport = {0, 0, VIEW, VIEW, 0, 1};

/* Pixels at the limit of single precision may be drawn or not. */
static double tolerance = 2e-3;

/* A failed comparison is printed and counted, so that one run shows all. */
static unsigned failures;

/* Pixels whose distances were compared, and those where nothing is exact. */
static unsigned compared, skipped;

/* The components of a smooth varying that follow the distances. */
#define NUM_VAR 4

struct clip_vertex {
   float pos[4];
   float dist[MAX_CLIP + NUM_VAR];
   float bary[4];
};

struct clip_run {
   struct clip_vertex in[3];
   struct poly_geometry_params params;
   struct clip_vertex cur, out[HK_CONSERVATIVE_OUT_MAX_VERTS + MAX_CLIP];
   unsigned count;
};

static float *
clip_slot(struct clip_vertex *v, unsigned location)
{
   switch (location) {
   case VARYING_SLOT_POS:
      return v->pos;
   case VARYING_SLOT_CLIP_DIST0:
   case VARYING_SLOT_CLIP_DIST1:
      return v->dist + 4 * (location - VARYING_SLOT_CLIP_DIST0);
   case VARYING_SLOT_VAR0:
      return v->dist + MAX_CLIP;
   case POLY_BARYCENTRIC_SLOT:
   case POLY_BARYCENTRIC_NOPERSPECTIVE_SLOT:
      return v->bary;
   default:
      CHECK(!"unexpected varying");
      return NULL;
   }
}

static bool
gs_intrinsic(struct hk_eval_env *env, nir_intrinsic_instr *intr)
{
   struct clip_run *run = env->data;
   uint64_t *def = nir_intrinsic_infos[intr->intrinsic].has_dest
                      ? env->ssa[intr->def.index]
                      : NULL;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_per_vertex_input: {
      const unsigned v = hk_eval_read_ssa(env, intr->src[0].ssa, 0);
      const unsigned location = nir_intrinsic_io_semantics(intr).location +
                                hk_eval_read_ssa(env, intr->src[1].ssa, 0);
      CHECK(v < 3 && intr->def.bit_size == 32);
      const float *slot = clip_slot(&run->in[v], location);
      for (unsigned c = 0; c < intr->def.num_components; ++c)
         def[c] = hk_eval_f2u(slot[nir_intrinsic_component(intr) + c]);
      return true;
   }
   case nir_intrinsic_load_geometry_param_buffer_poly:
   case nir_intrinsic_load_provoking_last:
      def[0] = 0;
      return true;
   case nir_intrinsic_load_global: {
      const uint64_t offset = hk_eval_read_ssa(env, intr->src[0].ssa, 0);
      const unsigned size_B = intr->def.bit_size / 8;
      CHECK(offset + size_B * intr->def.num_components <= sizeof(run->params));
      for (unsigned c = 0; c < intr->def.num_components; ++c) {
         def[c] = 0;
         memcpy(&def[c], (const char *)&run->params + offset + c * size_B,
                size_B);
      }
      return true;
   }
   case nir_intrinsic_store_output: {
      const unsigned location = nir_intrinsic_io_semantics(intr).location +
                                hk_eval_read_ssa(env, intr->src[1].ssa, 0);
      float *slot = clip_slot(&run->cur, location);
      u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
         slot[nir_intrinsic_component(intr) + c] =
            hk_eval_u2f(hk_eval_read_ssa(env, intr->src[0].ssa, c));
      }
      return true;
   }
   case nir_intrinsic_emit_vertex:
      CHECK(run->count < ARRAY_SIZE(run->out));
      run->out[run->count++] = run->cur;
      return true;
   case nir_intrinsic_end_primitive:
      return true;
   default:
      return false;
   }
}

/* What the rasterizer hands a fragment shader at one pixel. */
struct clip_fragment {
   const struct clip_vertex *v;
   double weight[3];
   float read[MAX_CLIP];
};

static bool
fs_intrinsic(struct hk_eval_env *env, nir_intrinsic_instr *intr)
{
   struct clip_fragment *frag = env->data;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_barycentric_pixel:
      return true;
   case nir_intrinsic_load_interpolated_input: {
      const unsigned first = 4 * (nir_intrinsic_io_semantics(intr).location -
                                  VARYING_SLOT_CLIP_DIST0 +
                                  hk_eval_read_ssa(env, intr->src[1].ssa, 0)) +
                             nir_intrinsic_component(intr);
      for (unsigned c = 0; c < intr->def.num_components; ++c) {
         double sum = 0.0;
         for (unsigned i = 0; i < 3; ++i)
            sum += frag->weight[i] * frag->v[i].dist[first + c];
         env->ssa[intr->def.index][c] = hk_eval_f2u(sum);
      }
      return true;
   }
   case nir_intrinsic_store_output: {
      const unsigned first =
         4 * (nir_intrinsic_io_semantics(intr).location - FRAG_RESULT_DATA0) +
         nir_intrinsic_component(intr);
      u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
         frag->read[first + c] =
            hk_eval_u2f(hk_eval_read_ssa(env, intr->src[0].ssa, c));
      }
      return true;
   }
   default:
      return false;
   }
}

/* What the driver tells the geometry shader of the viewport. */
static void
set_viewport_params(struct poly_geometry_params *params)
{
   static struct hk_cmd_buffer cmd;
   struct vk_dynamic_graphics_state *dyn = &cmd.vk.dynamic_graphics_state;
   dyn->vp.viewport_count = 1;
   dyn->vp.viewports[0] = viewport;
   cmd.state.gfx.render.cr.width = VIEW;
   cmd.state.gfx.render.cr.height = VIEW;
   CHECK(hk_set_conservative_half_px(&cmd, VARYING_BIT_POS, params));
}

static void
run_shader(nir_shader *s,
           bool (*intrinsic)(struct hk_eval_env *, nir_intrinsic_instr *),
           void *data)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   struct hk_eval_env env = {
      .ssa = calloc(impl->ssa_alloc, sizeof(uint64_t[4])),
      .num_ssa = impl->ssa_alloc,
      .intrinsic = intrinsic,
      .data = data,
   };
   CHECK(env.ssa);
   nir_block *prev = NULL;
   hk_eval_cf_list(&env, &impl->body, &prev);
   free(env.ssa);
}

static nir_shader *
finish_shader(nir_shader *s)
{
   NIR_PASS(_, s, nir_lower_alu_to_scalar, NULL, NULL);
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, s, nir_opt_algebraic);
      NIR_PASS(progress, s, nir_opt_copy_prop);
      NIR_PASS(progress, s, nir_opt_cse);
      NIR_PASS(progress, s, nir_opt_constant_folding);
      NIR_PASS(progress, s, nir_opt_dce);
   } while (progress);
   nir_index_ssa_defs(nir_shader_get_entrypoint(s));
   return s;
}

static uint64_t
clip_slots(unsigned clips)
{
   return (clips > 0 ? VARYING_BIT_CLIP_DIST0 : 0) |
          (clips > 4 ? VARYING_BIT_CLIP_DIST1 : 0);
}

static nir_shader *
conservative_gs(const struct poly_passthrough_gs_key *key)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &agx_nir_options, "conservative");
   hk_nir_passthrough_gs_conservative(&b, key);
   return finish_shader(b.shader);
}

static nir_shader *
vertex_pipeline_gs(unsigned clips)
{
   struct poly_passthrough_gs_key *key =
      calloc(1, poly_passthrough_gs_key_size(0));
   CHECK(key);
   key->prim = MESA_PRIM_TRIANGLES;
   key->outputs = VARYING_BIT_POS | clip_slots(clips) | VARYING_BIT_VAR(0);
   key->clip_distance_array_size = clips;
   for (unsigned i = 0; i < NUM_TOTAL_VARYING_SLOTS; ++i) {
      key->output_components[i] = 4;
      key->output_types[i] = nir_type_uint32;
   }
   nir_shader *s = conservative_gs(key);
   free(key);
   return s;
}

/* Writes each gl_ClipDistance to a colour output. */
static nir_shader *
clip_distance_fs(unsigned clips)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "read clip distances");
   nir_def *bary =
      nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   for (unsigned slot = 0; slot < DIV_ROUND_UP(clips, 4); ++slot) {
      nir_def *value = nir_load_interpolated_input(
         &b, MIN2(clips - slot * 4, 4), 32, bary, nir_imm_int(&b, slot),
         .dest_type = nir_type_float32,
         .io_semantics.location = VARYING_SLOT_CLIP_DIST0,
         .io_semantics.num_slots = DIV_ROUND_UP(clips, 4));
      nir_store_output(&b, value, nir_imm_int(&b, 0),
                       .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0 + slot,
                       .io_semantics.num_slots = 1);
   }
   return finish_shader(b.shader);
}

/* The exact visible part of a triangle: a polygon of (x, y, w) with x and y in
 * pixels times w. */
#define EXACT_MAX (3 + MAX_CLIP + 1 + 4)
struct exact {
   double v[EXACT_MAX][3];
   unsigned count;
};

static void
exact_clip(struct exact *p, const double plane[3])
{
   struct exact out = {.count = 0};
   for (unsigned i = 0; i < p->count; ++i) {
      const double *a = p->v[i], *b = p->v[(i + 1) % p->count];
      const double da = a[0] * plane[0] + a[1] * plane[1] + a[2] * plane[2];
      const double db = b[0] * plane[0] + b[1] * plane[1] + b[2] * plane[2];
      CHECK(out.count + 2 <= EXACT_MAX);
      if (da > 0.0)
         memcpy(out.v[out.count++], a, sizeof(out.v[0]));
      if ((da > 0.0) != (db > 0.0)) {
         for (unsigned c = 0; c < 3; ++c)
            out.v[out.count][c] = a[c] + (b[c] - a[c]) * (da / (da - db));
         ++out.count;
      }
   }
   *p = out;
}

/* With `slack` each distance grows by that fraction of its largest value. */
static struct exact
exact_visible(const struct clip_vertex in[3], unsigned clips, double slack)
{
   /* Clip distances are linear in the weights of the vertices. */
   struct exact p = {.v = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, .count = 3};
   for (unsigned c = 0; c < clips; ++c) {
      double d[3] = {in[0].dist[c], in[1].dist[c], in[2].dist[c]};
      const double grow =
         slack * fmax(fmax(fabs(d[0]), fabs(d[1])), fabs(d[2]));
      for (unsigned v = 0; v < 3; ++v)
         d[v] += grow;
      if (isnan(d[0]) || isnan(d[1]) || isnan(d[2]))
         p.count = 0;
      if (d[0] < 0.0 || d[1] < 0.0 || d[2] < 0.0)
         exact_clip(&p, d);
   }
   for (unsigned i = 0; i < p.count; ++i) {
      double q[3] = {0};
      for (unsigned v = 0; v < 3; ++v) {
         const double w = in[v].pos[3];
         q[0] += p.v[i][v] * ((in[v].pos[0] + w) * viewport.width / 2 +
                              viewport.x * w);
         q[1] += p.v[i][v] * ((in[v].pos[1] + w) * viewport.height / 2 +
                              viewport.y * w);
         q[2] += p.v[i][v] * w;
      }
      memcpy(p.v[i], q, sizeof(q));
   }
   const double front[3] = {0, 0, 1};
   exact_clip(&p, front);
   return p;
}

/* The area in pixels of a polygon inside the square of a pixel that is `grow`
 * larger on each side. Negative if the polygon does not reach the square. */
static double
exact_area(const struct exact *visible, unsigned x, unsigned y, double grow)
{
   const double planes[4][3] = {
      {1, 0, -(x - grow)},
      {-1, 0, x + 1 + grow},
      {0, 1, -(y - grow)},
      {0, -1, y + 1 + grow},
   };
   struct exact p = *visible;
   for (unsigned i = 0; i < 4; ++i)
      exact_clip(&p, planes[i]);
   if (p.count < 3)
      return -1.0;

   double area = 0.0;
   for (unsigned i = 1; i + 1 < p.count; ++i) {
      double e[2][2];
      for (unsigned c = 0; c < 2; ++c) {
         const double origin = p.v[0][c] / p.v[0][2];
         e[0][c] = p.v[i][c] / p.v[i][2] - origin;
         e[1][c] = p.v[i + 1][c] / p.v[i + 1][2] - origin;
      }
      area += e[0][0] * e[1][1] - e[0][1] * e[1][0];
   }
   return fabs(area) / 2;
}

/* Where a vertex is in the framebuffer, in pixels. */
static void
vertex_place(const struct clip_vertex *v, double place[2])
{
   const double w = v->pos[3];
   place[0] = (v->pos[0] / w + 1.0) * viewport.width / 2 + viewport.x;
   place[1] = (v->pos[1] / w + 1.0) * viewport.height / 2 + viewport.y;
}

/* The perspective-correct weights of a triangle at a pixel centre. Returns
 * whether the triangle covers it. */
static bool
sample_triangle(const struct clip_vertex v[3], unsigned x, unsigned y,
                double weight[3])
{
   double p[3][2];
   for (unsigned i = 0; i < 3; ++i) {
      if (!(v[i].pos[3] > 0.0f))
         return false;
      vertex_place(&v[i], p[i]);
      p[i][0] -= x + 0.5;
      p[i][1] -= y + 0.5;
   }
   const double area = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) -
                       (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]);
   if (!(fabs(area) > 0.0))
      return false;

   bool covered = true;
   double sum = 0.0;
   for (unsigned i = 0; i < 3; ++i) {
      const unsigned j = (i + 1) % 3, k = (i + 2) % 3;
      weight[i] = (p[j][0] * p[k][1] - p[k][0] * p[j][1]) / area;
      covered &= weight[i] >= -1e-12;
      weight[i] /= v[i].pos[3];
      sum += weight[i];
   }
   for (unsigned i = 0; i < 3; ++i)
      weight[i] /= sum;
   return covered;
}

/* The distance `c` of the input triangle at a point in NDC, also outside it, or
 * a component of the varying.
 * Returns whether the plane of the triangle is well in front of the camera
 * there. */
static bool
exact_distance(const struct clip_vertex in[3], unsigned c, double x, double y,
               double *distance)
{
   const double q[3] = {x, y, 1};
   double det = 0.0, rhw = 0.0, sum = 0.0, scale = 0.0;
   for (unsigned i = 0; i < 3; ++i) {
      const float *a = in[(i + 1) % 3].pos, *b = in[(i + 2) % 3].pos;
      const double edge[3] = {
         (double)a[1] * b[3] - (double)a[3] * b[1],
         (double)a[3] * b[0] - (double)a[0] * b[3],
         (double)a[0] * b[1] - (double)a[1] * b[0],
      };
      const double u = edge[0] * q[0] + edge[1] * q[1] + edge[2] * q[2];
      if (i == 0)
         det = edge[0] * in[0].pos[0] + edge[1] * in[0].pos[1] +
               edge[2] * in[0].pos[3];
      rhw += u;
      sum += u * in[i].dist[c];
      scale = MAX2(scale, fabs(in[i].pos[3]));
   }
   *distance = sum / rhw;
   return rhw / det * scale > 0.05;
}

/* Draw the triangle with vertex `first` leading and compare the pixels with the
 * exact ones. If the fragment shader reads the distances, compare them as well.
 * Returns the number of pixels drawn. */
static unsigned
draw(nir_shader *gs, nir_shader *fs, unsigned clips,
     const struct clip_vertex tri[3], unsigned first, bool read, int expected,
     const char *name)
{
   struct clip_run run = {
      .params.flat_outputs =
         read ? ~(clip_slots(clips) | VARYING_BIT_VAR(0)) : UINT64_MAX,
   };
   set_viewport_params(&run.params);
   for (unsigned v = 0; v < 3; ++v) {
      const unsigned i = (first + v) % 3;
      const float var[NUM_VAR] = {i == 0, i == 1, 3.0f * i - 2, i * i - 5.0f};
      run.in[v] = tri[i];
      memcpy(run.in[v].dist + MAX_CLIP, var, sizeof(var));
   }
   run_shader(gs, gs_intrinsic, &run);
   CHECK(run.count <= gs->info.gs.vertices_out);
   CHECK(run.count == 0 || run.count >= 3);

   /* The strip may end a pixel outside of the framebuffer. */
   unsigned outside = 0;
   for (unsigned v = 0; v < run.count; ++v) {
      double place[2];
      vertex_place(&run.out[v], place);
      outside += !(MIN2(place[0], place[1]) >= -1.5 &&
                   MAX2(place[0], place[1]) <= VIEW + 1.5);
   }

   /* The dilation reaches 1/256 pixel further than half a pixel. */
   const struct exact visible = exact_visible(run.in, clips, 0.0);
   const struct exact largest = exact_visible(run.in, clips, 1e-6);
   unsigned count = 0, missing = 0, extra = 0, wrong = 0;
   for (unsigned p = 0; p < VIEW * VIEW; ++p) {
      const unsigned x = p % VIEW, y = p / VIEW;
      bool drawn = false;
      for (unsigned t = 0; t + 2 < run.count; ++t) {
         struct clip_fragment frag = {.v = &run.out[t]};
         bool covered = sample_triangle(frag.v, x, y, frag.weight);
         for (unsigned c = 0; covered && c < gs->info.clip_distance_array_size;
              ++c) {
            double distance = 0.0;
            for (unsigned i = 0; i < 3; ++i)
               distance += frag.weight[i] * frag.v[i].dist[c];
            covered = distance >= 0.0;
         }
         if (!covered)
            continue;

         drawn = true;
         /* A corner of the dilated triangle can lie where the plane of the
          * triangle is behind the camera. Nothing is exact there. */
         double ignored;
         bool exact = read;
         for (unsigned i = 0; exact && i < 3; ++i) {
            const float *pos = frag.v[i].pos;
            exact = exact_distance(run.in, 0, (double)pos[0] / pos[3],
                                   (double)pos[1] / pos[3], &ignored);
         }
         if (!exact) {
            skipped += read;
            continue;
         }
         compared++;
         run_shader(fs, fs_intrinsic, &frag);
         for (unsigned c = 0; c < MAX_CLIP + NUM_VAR; ++c) {
            double value = 0.0, distance;
            if (c < clips) {
               value = frag.read[c];
            } else if (c >= MAX_CLIP &&
                       (gs->info.outputs_written & VARYING_BIT_VAR(0))) {
               for (unsigned i = 0; i < 3; ++i)
                  value += frag.weight[i] * frag.v[i].dist[c];
            } else {
               continue;
            }
            const float scale =
               MAX2(MAX2(fabsf(run.in[0].dist[c]), fabsf(run.in[1].dist[c])),
                    fabsf(run.in[2].dist[c]));
            CHECK(exact_distance(
               run.in, c, (x + 0.5 - viewport.x) * 2 / viewport.width - 1,
               (y + 0.5 - viewport.y) * 2 / viewport.height - 1, &distance));
            wrong +=
               !(fabs(value - distance) <= 2e-3 * (scale + fabs(distance)));
         }
      }

      count += drawn;
      missing += !drawn && exact_area(&visible, x, y, -tolerance) > 1e-5;
      extra += drawn && exact_area(&largest, x, y, 1.0 / 256 + tolerance) < 0.0;
   }

   if (missing || extra || wrong || outside ||
       (expected >= 0 && count != expected)) {
      ++failures;
      fprintf(stderr,
              "FAIL %s, %u clip distances, vertex %u first, %s: %u pixels "
              "drawn, %u missing, %u extra, %u wrong values, %u of %u vertices "
              "far outside\n",
              name, clips, first, read ? "read" : "not read", count, missing,
              extra, wrong, outside, run.count);
   }
   return count;
}

struct clip_shaders {
   nir_shader *gs[MAX_CLIP + 1], *fs[MAX_CLIP + 1];
};

/* Triangles and planes in pixels: a plane keeps a * x + b * y + c >= 0. */
static const struct {
   const char *name;
   float tri[3][2];
   unsigned planes;
   float plane[MAX_CLIP][3];
   int pixels;
} cases[] = {
   /* The table of issue #3623. */
   {"covers the target, plane at x = 32.7",
    {{0, 0}, {128, 0}, {0, 128}},
    1,
    {{1, 0, -32.7f}},
    2048},
   {"inside, one edge on the plane at x = 32.7",
    {{32.7f, 0}, {160.7f, 0}, {32.7f, 128}},
    1,
    {{1, 0, -32.7f}},
    2048},
   {"inside, smaller than a pixel",
    {{32.7f, 32.2f}, {32.9f, 32.2f}, {32.8f, 32.4f}},
    1,
    {{1, 0, -32.6f}},
    1},
   {"clipped, plane 0.02 pixels past its edge",
    {{6, 32}, {32.3f, 6}, {32.3f, 58}},
    1,
    {{1, 0, -32.32f}},
    0},

   {"plane at x = 32.7, other side",
    {{0, 0}, {128, 0}, {0, 128}},
    1,
    {{-1, 0, 32.7f}},
    33 * 64},
   {"plane at y = 32.7",
    {{0, 0}, {128, 0}, {0, 128}},
    1,
    {{0, 1, -32.7f}},
    2048},
   {"steep distance",
    {{0, 0}, {128, 0}, {0, 128}},
    1,
    {{1e6f, 0, -32.7e6f}},
    2048},
   {"shallow distance",
    {{0, 0}, {128, 0}, {0, 128}},
    1,
    {{1e-6f, 0, -32.7e-6f}},
    2048},
   {"diagonal plane", {{0, 0}, {128, 0}, {0, 128}}, 1, {{1, 1, -64.3f}}, 2080},
   {"nearly vertical plane",
    {{0, 0}, {128, 0}, {0, 128}},
    1,
    {{1, -0.01f, -32.7f}},
    -1},
   {"plane along an edge",
    {{10, 10}, {50, 12}, {20, 55}},
    1,
    {{-2, 40, -379.9f}},
    -1},
   {"acute corner", {{2, 2}, {62, 3}, {62, 5}}, 1, {{-1, 30, -60}}, -1},
   {"one vertex left",
    {{5.5f, 5.5f}, {60, 8}, {8, 60}},
    1,
    {{-1, -1, 11.2f}},
    1},
   {"two planes, less than a pixel between them",
    {{0, 0}, {128, 0}, {0, 128}},
    2,
    {{1, 0, -20.3f}, {-1, 0, 20.6f}},
    64},
   {"four planes around part of a pixel",
    {{0, 0}, {128, 0}, {0, 128}},
    4,
    {{1, 0, -32.7f}, {-1, 0, 32.9f}, {0, 1, -10.2f}, {0, -1, 10.4f}},
    1},
   {"eight planes",
    {{0, 0}, {128, 0}, {0, 128}},
    8,
    {{1, 0, -8.7f},
     {-1, 0, 55.3f},
     {0, 1, -9.6f},
     {0, -1, 52.2f},
     {1, 1, -29.5f},
     {-1, -1, 98.5f},
     {1, -1, 34.4f},
     {-1, 1, 33.3f}},
    -1},
   {"eight planes, one cuts",
    {{0, 0}, {128, 0}, {0, 128}},
    8,
    {{0, 0, 1},
     {0, 0, 1},
     {0, 0, 1},
     {0, 0, 1},
     {0, 0, 0},
     {0, 0, 1},
     {1, 0, -32.7f},
     {0, 0, 2}},
    2048},
   {"two planes leave nothing",
    {{0, 0}, {128, 0}, {0, 128}},
    2,
    {{1, 0, -32.5f}, {-1, 0, 32.4f}},
    0},
   {"a plane leaves one vertex",
    {{10, 10}, {50, 10}, {10, 50}},
    1,
    {{-1, -1, 20}},
    0},
   {"a plane leaves one edge",
    {{10, 10}, {50, 10}, {10, 50}},
    1,
    {{0, -1, 10}},
    0},
};

/* With the same position in NDC, w only changes how a distance is
 * interpolated. The pixels stay the same. */
static const float w_values[][3] = {
   {1, 1, 1}, {1, 2, 0.5f}, {0.25f, 16, 1}, {100, 3, 40}, {0.01f, 0.04f, 0.02f},
};

static void
test_cases(const struct clip_shaders *s)
{
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const unsigned clips = cases[i].planes;
      for (unsigned wi = 0; wi < ARRAY_SIZE(w_values); ++wi) {
         struct clip_vertex tri[3] = {0};
         for (unsigned v = 0; v < 3; ++v) {
            const float *p = cases[i].tri[v], w = w_values[wi][v];
            tri[v].pos[0] = (p[0] * 2 / VIEW - 1) * w;
            tri[v].pos[1] = (p[1] * 2 / VIEW - 1) * w;
            tri[v].pos[2] = 0.25f * w;
            tri[v].pos[3] = w;
            for (unsigned c = 0; c < clips; ++c) {
               const float *plane = cases[i].plane[c];
               tri[v].dist[c] =
                  (plane[0] * p[0] + plane[1] * p[1] + plane[2]) * w;
            }
         }

         char name[128];
         snprintf(name, sizeof(name), "%s, w = %g %g %g", cases[i].name,
                  tri[0].pos[3], tri[1].pos[3], tri[2].pos[3]);
         for (unsigned test = 0; test < 6; ++test) {
            draw(s->gs[clips], s->fs[clips], clips, tri, test / 2, test & 1,
                 cases[i].pixels, name);
         }
      }
   }
}

static uint32_t random_state = 0x3623;

static float
random_float(float lo, float hi)
{
   random_state = random_state * 1664525 + 1013904223;
   return lo + (hi - lo) * ((random_state >> 8) / 16777216.0f);
}

/* Random triangles of every size, some of which reach behind the camera, with
 * random distances at their vertices. A plane can pass so close to a vertex
 * that the visible part, or one of its edges, is only as large as rounding
 * errors. */
static void
test_random(const struct clip_shaders *s)
{
   static const struct {
      const char *name;
      float size, w_lo, w_hi;
      bool behind;
      /* Each distance is 10^lo to 10^hi times as large at one vertex. */
      float lo, hi;
   } kinds[] = {
      {"random, w = 1", 1.2f, 1, 1, false},
      {"random small, w = 1", 0.1f, 1, 1, false},
      {"random tiny, w = 1", 0.01f, 1, 1, false},
      {"random, perspective", 1.2f, 0.1f, 10, false},
      {"random small, perspective", 0.1f, 0.1f, 10, false},
      {"random, behind the camera", 1.2f, 0.1f, 2, true},
      {"random, close to a vertex", 1.2f, 0.1f, 10, false, -5, -3},
      {"random, through a vertex", 1.2f, 0.1f, 10, false, -9, -6},
      {"random, behind the camera, close to a vertex", 1.2f, 0.1f, 2, true, -5,
       -3},
      {"random, behind the camera, through a vertex", 1.2f, 0.1f, 2, true, -9,
       -6},
   };

   for (unsigned i = 0; i < 6000; ++i) {
      const unsigned kind = i % ARRAY_SIZE(kinds);
      const unsigned clips = 1 + (i / ARRAY_SIZE(kinds)) % MAX_CLIP;
      const float cx = random_float(-0.8f, 0.8f),
                  cy = random_float(-0.8f, 0.8f);
      const float size = kinds[kind].size;
      struct clip_vertex tri[3] = {0};
      for (unsigned v = 0; v < 3; ++v) {
         float w = random_float(kinds[kind].w_lo, kinds[kind].w_hi);
         tri[v].pos[0] = (cx + random_float(-size, size)) * w;
         tri[v].pos[1] = (cy + random_float(-size, size)) * w;
         if (kinds[kind].behind && v == i % 3)
            w = -random_float(0.05f, 1);
         tri[v].pos[2] = 0.25f * w;
         tri[v].pos[3] = w;

         /* Fewer negative distances with more planes, to leave some area. */
         for (unsigned c = 0; c < clips; ++c)
            tri[v].dist[c] =
               random_float(clips > 2 ? -0.4f : -1.0f, 1) *
               (v == c % 3
                   ? powf(10, random_float(kinds[kind].lo, kinds[kind].hi))
                   : 1);
      }
      draw(s->gs[clips], s->fs[clips], clips, tri, i % 3, (i / 3) & 1, -1,
           kinds[kind].name);
   }
}

/* The triangles of aurora-viewport-range, which found issue #4143: an edge
 * through the framebuffer, and corners up to one and a half times the size of a
 * viewport away that is much larger. Some have a corner behind the camera. */
static void
test_large_viewports(const struct clip_shaders *s)
{
   static const struct {
      const char *name;
      VkViewport vp;
   } viewports[] = {
      {"viewport of 8K, 4 times", {0, 0, 30720, 17280, 0, 1}},
      {"viewport of 4K, 8.5 times", {-14848, -8352, 32768, 18432, 0, 1}},
      {"viewport upside down", {0, 24576, 24576, -24576, 0, 1}},
      {"high viewport", {-20, -20000, 420, 24000, 0, 1}},
   };
   const VkViewport ordinary = viewport;
   const double ordinary_tolerance = tolerance;
   tolerance = 0.05;

   for (unsigned i = 0; i < ARRAY_SIZE(viewports) * 16; ++i) {
      const unsigned vp = i / 16, kind = i % 4;
      viewport = viewports[vp].vp;
      const float reach =
         1.5f * MAX2(fabsf(viewport.width), fabsf(viewport.height));
      const float x = random_float(16, 48), y = random_float(16, 48);
      const float angle = random_float(0, 2 * (float)M_PI);

      struct clip_vertex tri[3] = {0};
      for (unsigned v = 0; v < 3; ++v) {
         /* Two against each other, and the third at a right angle. If the
          * first one is behind the camera, both are on the same side: the edge
          * goes on from the second one, away from the first. */
         const bool behind = kind == 3 && v == 0;
         const float turn = v == 2 ? 0.5f : behind ? 1.0f : v;
         const float a = angle + (float)M_PI * turn;
         const float far =
            random_float(0.3f, 1.0f) * reach * (behind ? 3.0f : 1.0f);
         const float px = x + cosf(a) * far, py = y + sinf(a) * far;
         const float w =
            (kind & 1 ? random_float(1, 4) : 1.0f) * (behind ? -1 : 1);
         tri[v].pos[0] = ((px - viewport.x) / viewport.width * 2 - 1) * w;
         tri[v].pos[1] = ((py - viewport.y) / viewport.height * 2 - 1) * w;
         tri[v].pos[2] = 0.25f * w;
         tri[v].pos[3] = w;
         tri[v].dist[0] = (px - 20.3f) * w;
      }
      for (unsigned clips = 0; clips < 2; ++clips) {
         draw(s->gs[clips], s->fs[clips], clips, tri, i % 3, true, -1,
              viewports[vp].name);
      }
   }

   viewport = ordinary;
   tolerance = ordinary_tolerance;
}

/* Zero of either sign is inside. A NaN hides the triangle. */
static void
test_special(const struct clip_shaders *s)
{
   static const struct {
      float dist[3];
      bool drawn;
   } special[] = {
      {{0.0f, 0.0f, 0.0f}, true},    {{-0.0f, -0.0f, -0.0f}, true},
      {{-0.0f, 0.78f, 0.0f}, true},  {{1e30f, 1e30f, 1e30f}, true},
      {{-0.0f, -1.0f, 0.0f}, false}, {{-1.0f, -1.0f, -1.0f}, false},
      {{NAN, 1.0f, 1.0f}, false},    {{NAN, 0.0f, 0.0f}, false},
      {{NAN, -1.0f, 1.0f}, false},   {{NAN, -1.0f, -1.0f}, false},
      {{NAN, NAN, NAN}, false},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(special); ++i) {
      for (unsigned c = 0; c < MAX_CLIP; ++c) {
         struct clip_vertex tri[3] = {
            {.pos = {0.02f, -0.8f, 0.25f, 1}},
            {.pos = {0.8f, 0, 0.25f, 1}},
            {.pos = {0.02f, 0.8f, 0.25f, 1}},
         };
         for (unsigned v = 0; v < 3; ++v) {
            for (unsigned d = 0; d < MAX_CLIP; ++d)
               tri[v].dist[d] = d == c ? special[i].dist[v] : 1.0f;
         }
         for (unsigned first = 0; first < 3; ++first) {
            const unsigned pixels =
               draw(s->gs[MAX_CLIP], s->fs[MAX_CLIP], MAX_CLIP, tri, first,
                    false, -1, "special distances");
            if ((pixels > 0) != special[i].drawn) {
               ++failures;
               fprintf(stderr, "FAIL distances %g %g %g: %u pixels drawn\n",
                       tri[0].dist[c], tri[1].dist[c], tri[2].dist[c], pixels);
            }
         }
      }
   }
}

/* The key of the shader that the last selection compiled. */
static struct poly_passthrough_gs_key captured_key;

static VkResult
capture_meta_shader(struct hk_device *dev, const struct hk_internal_key *input,
                    const struct poly_passthrough_gs_key *gs,
                    struct hk_api_shader **out)
{
   CHECK(input->builder == hk_nir_passthrough_gs_conservative);
   CHECK(!gs->xfb_info.output_count);
   captured_key = *gs;
   *out = calloc(1, sizeof(struct hk_api_shader));
   return *out ? VK_SUCCESS : VK_ERROR_OUT_OF_HOST_MEMORY;
}

/* Select the geometry shader that dilates the triangles of a mesh shader with
 * these outputs, of which user output i has comps[i] components. */
static void
select_mesh_gs(uint64_t outputs, unsigned clips, const uint8_t comps[32])
{
   static struct hk_physical_device pdev;
   static struct hk_device dev;
   static struct hk_cmd_buffer cmd;
   struct hk_api_shader *mesh =
      calloc(1, sizeof(struct hk_api_shader) +
                   HK_MESH_VARIANTS * sizeof(struct hk_shader));
   struct hk_api_shader *fs =
      calloc(1, sizeof(struct hk_api_shader) + sizeof(struct hk_shader));
   CHECK(mesh && fs);
   memset(&cmd, 0, sizeof(cmd));
   dev.vk.physical = &pdev.vk;
   cmd.vk.base.device = &dev.vk;
   if (!dev.kernels.ht)
      CHECK(hk_init_internal_shaders(&dev.kernels) == VK_SUCCESS);

   struct vk_dynamic_graphics_state *dyn = &cmd.vk.dynamic_graphics_state;
   dyn->rs.conservative_mode =
      VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT;
   dyn->rs.polygon_mode = VK_POLYGON_MODE_FILL;

   mesh->vk.stage = MESA_SHADER_MESH;
   struct hk_shader *mesh_sw = hk_sw_mesh_variant(mesh);
   mesh_sw->compiled = true;
   mesh_sw->info.mesh.prim = MESA_PRIM_TRIANGLES;
   mesh_sw->info.clip_distance_array_size = clips;
   mesh_sw->b.info.outputs = outputs;
   memcpy(&mesh_sw->info.output_components[VARYING_SLOT_VAR0], comps, 32);
   fs->vk.stage = MESA_SHADER_FRAGMENT;
   cmd.state.gfx.shaders[MESA_SHADER_MESH] = mesh;
   cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs;

   hk_handle_conservative_mesh_gs(&cmd);
   CHECK(cmd.state.gfx.conservative_gs);
   free(fs);
   free(mesh);
}

/* A mesh shader's triangles go through the same geometry shader. */
static struct clip_shaders
mesh_shaders(unsigned clips)
{
   static const uint8_t comps[32] = {4};
   select_mesh_gs(VARYING_BIT_POS | clip_slots(clips) | VARYING_BIT_VAR(0),
                  clips, comps);
   CHECK(captured_key.clip_distance_array_size == clips);

   struct clip_shaders s = {0};
   s.gs[clips] = conservative_gs(&captured_key);
   s.fs[clips] = clip_distance_fs(clips);
   return s;
}

/* The outputs of a mesh shader are passed on as vec4 too, unless that takes
 * more words than the hardware interpolates (issue #3770). */
static void
test_mesh_output_sizes(void)
{
   static const struct {
      unsigned vec3s, vec4s, clips;
      uint64_t others;
      bool padded;
   } cases[] = {
      {2, 0, .padded = true},
      {30, 1, .padded = true},
      {30, 1, .others = VARYING_BIT_PRIMITIVE_ID},
      {30, 1, .others = VARYING_BIT_VIEWPORT},
      {30, 1, .clips = 1},
      {29, 1, .clips = 4, .padded = true},
      {29, 1, .clips = 5},
      {31, 1},
      {1, 30, .others = VARYING_BIT_VIEWPORT},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const unsigned vars = cases[i].vec3s + cases[i].vec4s;
      uint8_t comps[32] = {0};
      memset(comps, 3, cases[i].vec3s);
      memset(comps + cases[i].vec3s, 4, cases[i].vec4s);
      /* One that has no store left. */
      if (i == ARRAY_SIZE(cases) - 1)
         comps[0] = 0;

      memset(&captured_key, 0, sizeof(captured_key));
      select_mesh_gs(VARYING_BIT_POS | clip_slots(cases[i].clips) |
                        BITFIELD64_RANGE(VARYING_SLOT_VAR0, vars) |
                        cases[i].others,
                     cases[i].clips, comps);
      CHECK(captured_key.outputs & VARYING_BIT_VAR(vars - 1));
      CHECK(captured_key.output_components[VARYING_SLOT_POS] == 4);
      CHECK(captured_key.output_components[VARYING_SLOT_VIEWPORT] == 1);
      for (unsigned var = 0; var < vars; ++var) {
         CHECK(captured_key.output_components[VARYING_SLOT_VAR0 + var] ==
               (cases[i].padded ? 4 : MAX2(comps[var], 1)));
      }
   }
}

/* A depth-only conservative pass (VARYING_BIT_POS only, k0/k1/k2 dead) and a
 * colour pass (varyings/barycentrics live, sharing l_i * inv_w[i] and u_i)
 * must emit bit-identical clip-space positions on both the fast and near-plane
 * paths so Reverse-Z EQUAL/GREATER_EQUAL G-buffer draws do not self-reject. */
static void
test_position_invariance(void)
{
   struct poly_passthrough_gs_key *k_pos =
      calloc(1, poly_passthrough_gs_key_size(0));
   struct poly_passthrough_gs_key *k_var =
      calloc(1, poly_passthrough_gs_key_size(0));
   CHECK(k_pos && k_var);

   for (unsigned clips = 0; clips <= 2; clips += 2) {
      memset(k_pos, 0, poly_passthrough_gs_key_size(0));
      memset(k_var, 0, poly_passthrough_gs_key_size(0));
      k_pos->prim = k_var->prim = MESA_PRIM_TRIANGLES;
      k_pos->outputs = VARYING_BIT_POS | clip_slots(clips);
      k_var->outputs = VARYING_BIT_POS | clip_slots(clips) | VARYING_BIT_VAR(0);
      k_pos->clip_distance_array_size = k_var->clip_distance_array_size = clips;
      k_var->barycentrics = 3;
      for (unsigned i = 0; i < NUM_TOTAL_VARYING_SLOTS; ++i) {
         k_pos->output_components[i] = k_var->output_components[i] = 4;
         k_pos->output_types[i] = k_var->output_types[i] = nir_type_float32;
      }

      nir_shader *gs_pos = conservative_gs(k_pos);
      nir_shader *gs_var = conservative_gs(k_var);
      NIR_PASS(_, gs_pos, nir_opt_algebraic_late);
      NIR_PASS(_, gs_pos, nir_opt_copy_prop);
      NIR_PASS(_, gs_pos, nir_opt_dce);
      nir_index_ssa_defs(nir_shader_get_entrypoint(gs_pos));
      NIR_PASS(_, gs_var, nir_opt_algebraic_late);
      NIR_PASS(_, gs_var, nir_opt_copy_prop);
      NIR_PASS(_, gs_var, nir_opt_dce);
      nir_index_ssa_defs(nir_shader_get_entrypoint(gs_var));

      /* Deterministic perspective triangles covering both the fast path
       * (all w > 0 with distinct depths) and the near-plane-crossing path
       * (one vertex behind w <= 0). */
      static const struct clip_vertex tris[][3] = {
         {
            {{ -3.7f, -2.1f, 0.37f,  7.3f }, { 0.4f,  0.2f }},
            {{  5.9f, -1.3f, 0.19f, 13.7f }, { 0.3f,  0.5f }},
            {{  0.8f,  6.4f, 0.28f, 11.1f }, { 0.2f, -0.1f }},
         },
         {
            {{ -0.9f, -1.7f, 0.041f,  3.1f }, {  0.5f, 0.3f }},
            {{  4.2f,  0.6f, 0.019f, 19.3f }, { -0.2f, 0.4f }},
            {{ -2.4f,  5.1f, 0.027f,  8.9f }, {  0.1f, 0.6f }},
         },
         {
            {{ -1.2f, -0.8f, 0.90f, -0.5f }, {  0.5f, 0.4f }},
            {{  4.3f, -2.7f, 0.21f,  9.7f }, {  0.2f, 0.3f }},
            {{  1.1f,  5.2f, 0.14f, 14.3f }, { -0.1f, 0.2f }},
         },
         {
            {{  0.4f, -0.3f, 1.10f, -1.7f }, { 0.3f,  0.5f }},
            {{ -6.1f,  2.2f, 0.17f, 11.3f }, { 0.4f, -0.2f }},
            {{  3.5f,  4.9f, 0.09f, 17.9f }, { 0.2f,  0.1f }},
         },
      };

      for (unsigned t = 0; t < ARRAY_SIZE(tris); ++t) {
         struct clip_run r_pos = {0}, r_var = {0};
         memcpy(r_pos.in, tris[t], sizeof(r_pos.in));
         memcpy(r_var.in, tris[t], sizeof(r_var.in));
         set_viewport_params(&r_pos.params);
         set_viewport_params(&r_var.params);
         run_shader(gs_pos, gs_intrinsic, &r_pos);
         run_shader(gs_var, gs_intrinsic, &r_var);
         CHECK(r_pos.count >= 3);
         CHECK(r_pos.count == r_var.count);
         for (unsigned v = 0; v < r_pos.count; ++v) {
            CHECK(memcmp(r_pos.out[v].pos, r_var.out[v].pos,
                         sizeof(r_pos.out[v].pos)) == 0);
         }
      }

      ralloc_free(gs_pos);
      ralloc_free(gs_var);
   }

   free(k_pos);
   free(k_var);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   struct clip_shaders s = {0}, mesh = {0};
   s.gs[0] = vertex_pipeline_gs(0);
   s.fs[0] = clip_distance_fs(0);
   for (unsigned clips = 1; clips <= MAX_CLIP; ++clips) {
      s.gs[clips] = vertex_pipeline_gs(clips);
      s.fs[clips] = clip_distance_fs(clips);
      const struct clip_shaders one = mesh_shaders(clips);
      mesh.gs[clips] = one.gs[clips];
      mesh.fs[clips] = one.fs[clips];
   }
   test_mesh_output_sizes();
   test_position_invariance();
   test_cases(&s);
   test_cases(&mesh);
   test_special(&s);
   test_random(&s);
   test_large_viewports(&s);

   for (unsigned clips = 0; clips <= MAX_CLIP; ++clips) {
      ralloc_free(s.gs[clips]);
      ralloc_free(s.fs[clips]);
      ralloc_free(mesh.gs[clips]);
      ralloc_free(mesh.fs[clips]);
   }
   glsl_type_singleton_decref();
   if (failures) {
      fprintf(stderr, "%u conservative clip draws failed.\n", failures);
      return 1;
   }
   CHECK(compared > 5 * skipped);
   printf("hk_conservative_clip tests passed.\n");
   return 0;
}
