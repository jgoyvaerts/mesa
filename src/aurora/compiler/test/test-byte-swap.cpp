#include <cstdint>
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "agx_nir.h"
}

static uint32_t
evaluate_swap(nir_scalar value, nir_def *input, uint32_t word)
{
   value = nir_scalar_chase_movs(value);
   if (value.def == input)
      return word;
   if (nir_scalar_is_const(value))
      return nir_scalar_as_uint(value);
   if (!nir_scalar_is_alu(value)) {
      ADD_FAILURE() << "Unexpected instruction";
      return 0;
   }
   auto src = [&](unsigned i) {
      return evaluate_swap(nir_scalar_chase_alu_src(value, i), input, word);
   };
   switch (nir_scalar_alu_op(value)) {
   case nir_op_ior: return src(0) | src(1);
   case nir_op_iadd: return src(0) + src(1);
   case nir_op_iand: return src(0) & src(1);
   case nir_op_ishl: return src(0) << (src(1) & 31);
   case nir_op_ushr: return src(0) >> (src(1) & 31);
   case nir_op_extr_agx: {
      uint64_t pair = (uint64_t(src(1)) << 32) | src(0);
      uint32_t shift = src(2) & 127;
      uint32_t result = shift >= 64 ? 0 : uint32_t(pair >> shift);
      return src(3) ? result & ((1u << src(3)) - 1) : result;
   }
   default: ADD_FAILURE() << "Unexpected opcode"; return 0;
   }
}

static nir_def *
swap_expression(nir_builder *b, nir_def *input, bool share, bool wrong_mask)
{
   nir_def *shift = nir_ushr_imm(b, input, 8);
   if (share)
      nir_store_agx(b, shift, nir_imm_int64(b, 0x1000), nir_imm_int(b, 0));
   nir_def *middle = nir_iand_imm(b, shift, wrong_mask ? 0xff01 : 0xff00);
   nir_def *high = nir_ior(b, nir_ishl_imm(b, input, 24),
                            nir_iand_imm(b, nir_ishl_imm(b, input, 8), 0xff0000));
   return nir_ior(b, nir_ushr_imm(b, input, 24), nir_ior(b, middle, high));
}

TEST(ByteSwap, ExactAllByteValuesAndWordEdges)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "word byte order");
   nir_def *input = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *keep = nir_mov(&b, swap_expression(&b, input, false, false));
   ASSERT_TRUE(agx_nir_fuse_algebraic_late(b.shader));
   nir_scalar output = nir_scalar_chase_alu_src(nir_get_scalar(keep, 0), 0);
   auto check = [&](uint32_t word) {
      uint32_t expected = ((word & 255) << 24) | ((word & 0xff00) << 8) |
                          ((word >> 8) & 0xff00) | (word >> 24);
      EXPECT_EQ(evaluate_swap(output, input, word), expected) << word;
   };
   for (uint32_t byte = 0; byte < 256; ++byte)
      for (unsigned shift : {0u, 8u, 16u, 24u}) {
         check(byte << shift);
         check(~(byte << shift));
      }
   for (uint32_t word : {0u, ~0u, 0x12345678u, 0x80000000u, 0x7fffffffu})
      check(word);
   uint32_t random = 0x98762341;
   for (unsigned i = 0; i < 10000; ++i) {
      random ^= random << 13; random ^= random >> 17; random ^= random << 5;
      check(random);
   }
   nir_validate_shader(b.shader, "word byte order");
   ralloc_free(b.shader);
}

TEST(ByteSwap, LeavesSharedAndDifferentMasksUnchanged)
{
   for (unsigned control = 0; control < 2; ++control) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "unrelated byte operations");
      nir_def *input = agx_test_load_preamble(&b, 1, 32, 0);
      nir_mov(&b, swap_expression(&b, input, control == 0, control == 1));
      EXPECT_FALSE(agx_nir_fuse_algebraic_late(b.shader));
      ralloc_free(b.shader);
   }
}

TEST(FunnelShift, HighExtract)
{
   for (unsigned width : {8u, 16u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "top field and shifted word");
      nir_def *lo = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *hi = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *field = width == 16 ? nir_extract_u16(&b, lo, nir_imm_int(&b, 1))
                                   : nir_extract_u8(&b, lo, nir_imm_int(&b, 3));
      nir_def *shift = nir_ishl_imm(&b, hi, width);
      nir_def *keep = nir_mov(&b, nir_ior(&b, shift, field));
      ASSERT_TRUE(agx_nir_fuse_algebraic_late(b.shader));
      nir_scalar out = nir_scalar_chase_alu_src(nir_get_scalar(keep, 0), 0);
      ASSERT_EQ(nir_scalar_alu_op(out), nir_op_extr_agx);
      EXPECT_EQ(nir_scalar_chase_alu_src(out, 0).def, lo);
      EXPECT_EQ(nir_scalar_chase_alu_src(out, 1).def, hi);
      EXPECT_EQ(nir_scalar_as_uint(nir_scalar_chase_alu_src(out, 2)),
                32 - width);
      EXPECT_EQ(nir_scalar_as_uint(nir_scalar_chase_alu_src(out, 3)), 0u);
      nir_validate_shader(b.shader, "top field and shifted word");
      ralloc_free(b.shader);
   }
}

TEST(FunnelShift, ReassociatedAdd)
{
   const uint32_t bias = 0x87654321;
   for (unsigned l = 1; l < 32; ++l) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "rotate of a sum");
      nir_def *input = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *sum = nir_iadd_imm(&b, input, bias);
      nir_def *lo = nir_ushr_imm(&b, sum, 32 - l);
      nir_def *hi = nir_iadd_imm(&b, nir_ishl_imm(&b, input, l), bias << l);
      nir_def *keep = nir_mov(&b, nir_ior(&b, hi, lo));
      ASSERT_TRUE(agx_nir_fuse_algebraic_late(b.shader));
      nir_scalar out = nir_scalar_chase_alu_src(nir_get_scalar(keep, 0), 0);
      ASSERT_EQ(nir_scalar_alu_op(out), nir_op_extr_agx);
      for (uint32_t x : {0u, 1u, ~0u, -bias, -bias - 1, 0x80000000u}) {
         uint32_t y = x + bias;
         EXPECT_EQ(evaluate_swap(out, input, x), (y << l) | (y >> (32 - l)));
      }
      nir_validate_shader(b.shader, "rotate of a sum");
      ralloc_free(b.shader);
   }
}

TEST(FunnelShift, RejectMismatchedAddOrShifts)
{
   const struct {
      unsigned left, right, offset;
   } cases[] = {
      {7, 25, (3u << 7) + 1}, /* Wrong bias */
      {7, 26, 3u << 7},       /* Gap */
      {7, 24, 3u << 7},       /* Overlap */
      {0, 32, 3},             /* Shift counts wrap in NIR */
      {32, 0, 3},
   };

   for (auto c : cases) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "unrelated add and shifts");
      nir_def *input = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *lo =
         nir_ushr(&b, nir_iadd_imm(&b, input, 3), nir_imm_int(&b, c.right));
      nir_def *hi = nir_iadd_imm(
         &b, nir_ishl(&b, input, nir_imm_int(&b, c.left)), c.offset);
      nir_def *keep = nir_mov(&b, nir_ior(&b, hi, lo));

      /* The high add can still fuse with its shift to form an IMAD. */
      agx_nir_fuse_algebraic_late(b.shader);
      nir_scalar out = nir_scalar_chase_alu_src(nir_get_scalar(keep, 0), 0);
      EXPECT_EQ(nir_scalar_alu_op(out), nir_op_ior);
      nir_validate_shader(b.shader, "unrelated add and shifts");
      ralloc_free(b.shader);
   }
}

static nir_def *
high_field(nir_builder *b, nir_def *x, unsigned shift, bool extract)
{
   if (!extract)
      return nir_ushr(b, x, nir_imm_int(b, shift));
   return shift == 16 ? nir_extract_u16(b, x, nir_imm_int(b, 1))
                      : nir_extract_u8(b, x, nir_imm_int(b, 3));
}

/* A constant above the shifted value is the high word of a funnel shift. */
TEST(FunnelShift, ConstantHighWord)
{
   for (unsigned shift = 1; shift < 32; ++shift) {
      for (bool extract : {false, true}) {
         if (extract && shift != 16 && shift != 24)
            continue;
         for (uint32_t fill : {1u, 0x7fu, 0x2aaaaaaau, ~0u}) {
            const uint32_t k = fill << (32 - shift);
            SCOPED_TRACE(shift);
            SCOPED_TRACE(k);
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "constant high bits");
            nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
            nir_def *keep = nir_mov(
               &b, nir_ior(&b, high_field(&b, x, shift, extract),
                           nir_imm_int(&b, k)));
            ASSERT_TRUE(agx_nir_fuse_algebraic_late(b.shader));
            nir_validate_shader(b.shader, "constant high bits");
            nir_scalar out =
               nir_scalar_chase_alu_src(nir_get_scalar(keep, 0), 0);
            ASSERT_EQ(nir_scalar_alu_op(out), nir_op_extr_agx);
            uint32_t word = 0x98762341;
            for (unsigned i = 0; i < 64; ++i) {
               word ^= word << 13; word ^= word >> 17; word ^= word << 5;
               EXPECT_EQ(evaluate_swap(out, x, word), (word >> shift) | k);
            }
            for (uint32_t edge : {0u, 1u, 0x80000000u, 0x7fffffffu, ~0u})
               EXPECT_EQ(evaluate_swap(out, x, edge), (edge >> shift) | k);
            ralloc_free(b.shader);
         }
      }
   }
}

TEST(FunnelShift, RejectOverlappingConstantOrWrappedShift)
{
   const struct {
      unsigned shift;
      bool extract;
      uint32_t k;
   } cases[] = {
      {9, false, 0x3fc00000}, /* One bit below the vacated field */
      {9, false, 0x3f800001},
      {1, false, 0xc0000000},
      {31, false, 0x80000001},
      {16, true, 0xffff8000},
      {24, true, 0xffffff80},
      {0, false, 0x3f800000}, /* Shift counts wrap in NIR */
      {32, false, 0x3f800000},
      {41, false, 0x3f800000},
   };

   for (auto c : cases) {
      SCOPED_TRACE(c.shift);
      SCOPED_TRACE(c.k);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "overlapping constant");
      nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
      nir_mov(&b, nir_ior(&b, high_field(&b, x, c.shift, c.extract),
                          nir_imm_int(&b, c.k)));
      EXPECT_FALSE(agx_nir_fuse_algebraic_late(b.shader));
      ralloc_free(b.shader);
   }

   /* The shift stays when something else reads it, and every component of a
    * vector has to qualify. */
   for (bool vector : {false, true}) {
      SCOPED_TRACE(vector);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "shared shift or vector");
      nir_def *x = agx_test_load_preamble(&b, vector ? 2 : 1, 32, 0);
      nir_def *shift = nir_ushr_imm(&b, x, 9);
      if (!vector)
         nir_store_agx(&b, shift, nir_imm_int64(&b, 0x1000),
                       nir_imm_int(&b, 0));
      nir_mov(&b, nir_ior(&b, shift,
                          vector ? nir_imm_ivec2(&b, 0x3f800000, 0x3fc00000)
                                 : nir_imm_int(&b, 0x3f800000)));
      EXPECT_FALSE(agx_nir_fuse_algebraic_late(b.shader));
      ralloc_free(b.shader);
   }
}
