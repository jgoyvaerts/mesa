/*
 * Copyright 2027 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <cmath>
#include <cstring>
#include <gtest/gtest.h>
#include "agx_compile.h"
#include "agx_test.h"
extern "C" {
#include "agx_nir.h"
}

namespace {

const uint32_t edges[] = {
   0x00000000, 0x80000000,                         /* zeros */
   0x00000001, 0x80000001, 0x007fffff, 0x807fffff, /* subnormals */
   0x00800000, 0x80800000, 0x00800001, 0x80800001, /* smallest normals */
   0x33800000, 0x3f7fffff, 0x3f800000, 0xbf800000, 0x3f800001, 0x4b800000,
   0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000, /* largest, infinities */
   0x7fc00000, 0xffc00000, 0x7f800001, 0xff812345, /* quiet, signaling NaN */
};

float
flush(float x, bool ftz)
{
   return ftz && std::fpclassify(x) == FP_SUBNORMAL ? std::copysign(0.0f, x)
                                                    : x;
}

struct inputs {
   nir_def *x, *s, *c;
   float vx, vs;
   bool vc, ftz;
};

/* Evaluate the way the hardware does: arithmetic may flush its operands and
 * results, moves, selects and source negations do not. */
float
evaluate(nir_scalar v, const inputs &in)
{
   v = nir_scalar_chase_movs(v);
   if (v.def == in.x)
      return in.vx;
   if (v.def == in.s)
      return in.vs;
   if (nir_scalar_is_const(v))
      return nir_scalar_as_float(v);
   if (!nir_scalar_is_alu(v)) {
      ADD_FAILURE() << "unexpected instruction";
      return 0;
   }

   auto src = [&](unsigned i) {
      return evaluate(nir_scalar_chase_alu_src(v, i), in);
   };
   auto arith = [&](unsigned i) { return flush(src(i), in.ftz); };
   switch (nir_scalar_alu_op(v)) {
   case nir_op_fneg:
      return -src(0);
   case nir_op_bcsel:
      EXPECT_EQ(nir_scalar_chase_alu_src(v, 0).def, in.c);
      return in.vc ? src(1) : src(2);
   case nir_op_fadd:
      return flush(arith(0) + arith(1), in.ftz);
   case nir_op_ffma:
      return flush(std::fma(arith(0), arith(1), arith(2)), in.ftz);
   default:
      ADD_FAILURE() << "unexpected opcode";
      return 0;
   }
}

nir_builder
shader(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   return b;
}

nir_def *
sign_select(nir_builder *b, nir_def *c, nir_def *s, bool negate_then)
{
   return negate_then ? nir_bcsel(b, c, nir_fneg(b, s), s)
                      : nir_bcsel(b, c, s, nir_fneg(b, s));
}

nir_op
op_of(nir_def *keep)
{
   return nir_scalar_alu_op(
      nir_scalar_chase_alu_src(nir_get_scalar(keep, 0), 0));
}

unsigned
count_op(nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         n += instr->type == nir_instr_type_alu &&
              nir_instr_as_alu(instr)->op == op;
      }
   }
   return n;
}

} /* namespace */

/* The rewrite is exact, so it applies under every floating-point control and
 * has to hand the control on to the FMA. */
TEST(FuseSignSelect, ExactUnderEveryFloatControl)
{
   const unsigned ctrls[] = {
      nir_fp_fast_math,
      nir_fp_exact,
      nir_fp_preserve_signed_zero,
      nir_fp_preserve_nan | nir_fp_preserve_inf,
      nir_fp_no_fast_math,
   };

   for (unsigned ctrl : ctrls) {
      for (unsigned form = 0; form < 8; ++form) {
         SCOPED_TRACE(ctrl);
         SCOPED_TRACE(form);
         nir_builder b = shader("sign select");
         nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
         nir_def *s = agx_test_load_preamble(&b, 1, 32, 2);
         nir_def *c = nir_ieq_imm(&b, agx_test_load_preamble(&b, 1, 32, 4), 0);
         b.fp_math_ctrl = ctrl;
         nir_def *sel = sign_select(&b, c, s, form & 1);
         if (form & 2)
            sel = nir_fneg(&b, sel);
         nir_def *sum = form & 4 ? nir_fadd(&b, sel, x) : nir_fadd(&b, x, sel);
         nir_def *keep = nir_mov(&b, sum);

         ASSERT_TRUE(agx_nir_fuse_algebraic_late(b.shader));
         nir_validate_shader(b.shader, "sign select");
         nir_scalar out = nir_scalar_chase_alu_src(nir_get_scalar(keep, 0), 0);
         ASSERT_EQ(nir_scalar_alu_op(out), nir_op_ffma);
         EXPECT_EQ(nir_def_as_alu(out.def)->fp_math_ctrl, ctrl);

         for (uint32_t ix : edges) {
            for (uint32_t is : edges) {
               for (unsigned mode = 0; mode < 4; ++mode) {
                  inputs in = {x,
                               s,
                               c,
                               uif(ix),
                               uif(is),
                               (mode & 1) != 0,
                               (mode & 2) != 0};
                  bool negate = in.vc == ((form & 1) != 0);
                  negate ^= (form & 2) != 0;
                  float addend = flush(negate ? -in.vs : in.vs, in.ftz);
                  float want = flush(flush(in.vx, in.ftz) + addend, in.ftz);
                  float got = evaluate(out, in);
                  if (std::isnan(want))
                     EXPECT_TRUE(std::isnan(got)) << ix << " " << is;
                  else
                     EXPECT_EQ(fui(got), fui(want)) << ix << " " << is;
               }
            }
         }
         ralloc_free(b.shader);
      }
   }
}

/* Octahedral normal decoding negates one value for two selects. */
TEST(FuseSignSelect, SharedNegation)
{
   nir_builder b = shader("octahedral decode");
   nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *y = agx_test_load_preamble(&b, 1, 32, 2);
   nir_def *t = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *zero = nir_imm_float(&b, 0.0f);
   nir_def *neg = nir_fneg(&b, t);
   nir_def *ox = nir_fadd(&b, x, nir_bcsel(&b, nir_fge(&b, x, zero), neg, t));
   nir_def *oy = nir_fadd(&b, y, nir_bcsel(&b, nir_fge(&b, y, zero), neg, t));
   nir_store_agx(&b, nir_vec2(&b, ox, oy), nir_imm_int64(&b, 0x1000),
                 nir_imm_int(&b, 0));

   ASSERT_TRUE(agx_nir_fuse_algebraic_late(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "octahedral decode");
   EXPECT_EQ(count_op(b.shader, nir_op_ffma), 2u);
   EXPECT_EQ(count_op(b.shader, nir_op_bcsel), 2u);
   EXPECT_EQ(count_op(b.shader, nir_op_fadd), 0u);
   EXPECT_EQ(count_op(b.shader, nir_op_fneg), 0u);
   ralloc_free(b.shader);
}

TEST(FuseSignSelect, RejectsOtherSelects)
{
   enum {
      DIFFERENT_VALUES,
      SAME_SIGN,
      ABSOLUTE_VALUE,
      SHARED_SELECT,
      SHARED_NEGATED_SELECT,
      HALF,
      COUNT,
   };
   const char *names[COUNT] = {
      "different values",      "same sign", "absolute value", "shared select",
      "shared negated select", "half",
   };

   for (unsigned kind = 0; kind < COUNT; ++kind) {
      SCOPED_TRACE(names[kind]);
      nir_builder b = shader(names[kind]);
      const unsigned bits = kind == HALF ? 16 : 32;
      nir_def *x = agx_test_load_preamble(&b, 1, bits, 0);
      nir_def *s = agx_test_load_preamble(&b, 1, bits, 2);
      nir_def *t = agx_test_load_preamble(&b, 1, bits, 4);
      nir_def *c = nir_ieq_imm(&b, agx_test_load_preamble(&b, 1, 32, 6), 0);
      nir_def *addr = nir_imm_int64(&b, 0x1000), *zero = nir_imm_int(&b, 0);

      nir_def *sel;
      switch (kind) {
      case DIFFERENT_VALUES:
         sel = nir_bcsel(&b, c, nir_fneg(&b, s), t);
         break;
      case SAME_SIGN:
         sel = nir_bcsel(&b, c, nir_fneg(&b, s), nir_fneg(&b, t));
         break;
      case ABSOLUTE_VALUE:
         sel = nir_bcsel(&b, c, nir_fneg(&b, nir_fabs(&b, s)), s);
         break;
      default:
         sel = sign_select(&b, c, s, true);
         break;
      }
      if (kind == SHARED_SELECT)
         nir_store_agx(&b, sel, addr, zero);
      if (kind == SHARED_NEGATED_SELECT) {
         sel = nir_fneg(&b, sel);
         nir_store_agx(&b, sel, addr, zero);
      }
      nir_def *keep = nir_mov(&b, nir_fadd(&b, x, sel));
      agx_nir_fuse_algebraic_late(b.shader);
      nir_validate_shader(b.shader, names[kind]);
      EXPECT_EQ(op_of(keep), nir_op_fadd);
      ralloc_free(b.shader);
   }
}

/* Count emitted instructions with and without the late fusion, for an
 * octahedral decode and for random bits turned into floats in [1, 2). */
TEST(FuseSignSelect, EmitsFewerInstructions)
{
   const struct {
      enum agx_chip chip;
      const char *name;
   } targets[] = {
      {AGX_CHIP_G14G, "AGX2"},
      {AGX_CHIP_G15S, "AGX3B"},
      {AGX_CHIP_G17G, "AGX3C"},
      {AGX_CHIP_G18G, "AGX3D"},
   };

   for (auto t : targets) {
      for (bool random : {false, true}) {
         SCOPED_TRACE(t.name);
         SCOPED_TRACE(random ? "random float" : "octahedral decode");
         unsigned instrs[2];
         for (bool fuse : {false, true}) {
            nir_builder b = shader("emitted instructions");
            b.shader->info.shared_size = 256;
            nir_def *offs = nir_ishl_imm(
               &b, nir_channel(&b, nir_load_local_invocation_id(&b), 0), 2);
            offs = nir_u2u16(&b, offs);
            nir_def *in = nir_load_shared(&b, 3, 32, offs);
            nir_intrinsic_set_align(nir_def_as_intrinsic(in), 4, 0);
            nir_def *out;
            if (random) {
               nir_def *f[3];
               for (unsigned i = 0; i < 3; ++i) {
                  f[i] = nir_ior_imm(
                     &b, nir_ushr_imm(&b, nir_channel(&b, in, i), 9),
                     0x3f800000);
               }
               out = nir_vec(&b, f, 3);
            } else {
               nir_def *p = nir_trim_vector(&b, in, 2);
               nir_def *s = nir_channel(&b, in, 2);
               nir_def *neg = nir_fneg(&b, s), *f[2];
               for (unsigned i = 0; i < 2; ++i) {
                  nir_def *v = nir_channel(&b, p, i);
                  nir_def *c = nir_fge(&b, v, nir_imm_float(&b, 0.0f));
                  f[i] = nir_fadd(&b, v, nir_bcsel(&b, c, neg, s));
               }
               out = nir_vec(&b, f, 2);
            }
            nir_intrinsic_instr *store = nir_store_shared(&b, out, offs);
            nir_intrinsic_set_align(store, 4, 0);

            agx_shader_key key = {};
            agx_device_key_set_target(&key.dev, t.chip);
            key.no_preamble = true;
            key.promote_constants = true;
            agx_preprocess_nir(b.shader);
            if (fuse)
               ASSERT_TRUE(agx_nir_fuse_algebraic_late(b.shader));
            nir_lower_alu_to_scalar(b.shader, NULL, NULL);
            nir_lower_load_const_to_scalar(b.shader);
            nir_opt_copy_prop(b.shader);
            nir_opt_cse(b.shader);
            nir_opt_dce(b.shader);
            agx_shader_part part = {};
            ASSERT_TRUE(agx_compile_shader_nir_postopt(b.shader, &key, &part));
            instrs[fuse] = part.info.stats.instrs;
            EXPECT_EQ(part.info.stats.spills + part.info.stats.fills, 0u);
            free(part.binary);
            ralloc_free(b.shader);
         }
         EXPECT_LT(instrs[1], instrs[0]);
      }
   }
}
