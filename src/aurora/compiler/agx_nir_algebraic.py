# Copyright 2022 Alyssa Rosenzweig
# Copyright 2021 Collabora, Ltd.
# Copyright 2016 Intel Corporation
# SPDX-License-Identifier: MIT

import argparse
import sys
import math

a = 'a'
b = 'b'
c = 'c'
d = 'd'
e = 'e'
f = 'f'

lower_sm5_shift = [
    # Codegen depends on this trivial case being optimized out: a bfeil mask of 0
    # means no mask. The first rule that matches wins, so this has to come before
    # the rules below that take any constant number of bits.
    (('ubitfield_extract', 'value', 'offset', 0), 0),
    (('ibitfield_extract', 'value', 'offset', 0), 0),
]

# Our shifts differ from SM5 for the upper bits. Mask to match the NIR
# behaviour. Because this happens as a late lowering, NIR won't optimize the
# masking back out (that happens in the main nir_opt_algebraic).
for s in [8, 16, 32, 64]:
    for shift in ["ishl", "ishr", "ushr"]:
        lower_sm5_shift += [((shift, f'a@{s}', b),
                             (shift, a, ('iand', b, s - 1)))]

    for shift in ["imadshl_agx", "imsubshl_agx"]:
        lower_sm5_shift += [((shift, f'a@{s}', b, c, d),
                             (shift, a, b, c, ('iand', d, s - 1)))]

    # bitfield_extracts do a shift internally, so we need to mask the offset parameter
    lower_sm5_shift += [
        # These are based on the lowerings from nir_opt_algebraic, but conditioned
        # on the number of bits not being constant. If the bit count is constant
        # (the happy path) we can use our native instruction instead.
        (('ibitfield_extract', f'value@{s}', 'offset', 'bits(is_not_const)'),
         ('bcsel', ('ieq', 0, 'bits'),
          0,
          ('ishr',
           ('ishl', 'value', ('isub', ('isub', 32, 'bits'), ('iand', 'offset', s - 1))),
           ('isub', 32, 'bits')))),
 
        (('ubitfield_extract', f'value@{s}', 'offset', 'bits(is_not_const)'),
         ('iand',
          ('ushr', 'value', ('iand', 'offset', s - 1)),
          ('bcsel', ('ieq', 'bits', 32),
           0xffffffff,
           ('isub', ('ishl', 1, 'bits'), 1)))),

        # At this point, bitfield extracts are constant. For constant in-range
        # 32-bit signed extracts, shift directly into the sign bit and
        # arithmetic-shift back (or just arithmetic-shift when extracting the
        # top bits), avoiding an intermediate ubitfield_extract. Otherwise
        # lower signed to unsigned + sign extend.
        *(
            [
                (('ibitfield_extract', 'a@32', 0, 32), a),
                (('ibitfield_extract(agx_is_top_const_ibfe32)', 'a@32',
                  '#offset', '#bits'),
                 ('ishr', a, ('isub', 32, 'bits'))),
                (('ibitfield_extract(agx_is_in_range_const_ibfe32)', 'a@32',
                  '#offset', '#bits'),
                 ('ishr',
                  ('ishl', a, ('isub', ('isub', 32, 'bits'), 'offset')),
                  ('isub', 32, 'bits'))),
            ]
            if s == 32
            else []
        ),
        (('ibitfield_extract', f'a@{s}', b, '#bits'),
         ('ishr', ('ishl', ('ubitfield_extract', a, ('iand', b, s - 1), 'bits'), ('isub', 32, 'bits')),
          ('isub', 32, 'bits'))),

        (("ibitfield_extract", f'a@{s}', 'offset', '#bits'),
         ("ibitfield_extract", a, ('iand', 'offset', s - 1), 'bits')),
        (("ubitfield_extract", f'value@{s}', 'offset', '#bits'),
         ("ubitfield_extract", 'value', ('iand', 'offset', s - 1), 'bits'))
    ]

# Based on the VIR lowering: step back one ulp when RTNE rounded away from zero.
def f2f16_rtz(x):
    return ('bcsel', ('flt', ('fabs', x), ('fabs', ('f2f32', ('f2f16_rtne', x)))),
            ('isub', ('f2f16_rtne', x), 1), ('f2f16_rtne', x))

# AGX2 and G18G narrow f32 to f16 to nearest even only. AGX3B and AGX3C have a
# native toward-zero narrowing and keep f2f16_rtz for the backend.
lower_f2f16_rtz = [
    (('f2f16_rtz', 'a@32'), f2f16_rtz(a)),
]

lower_pack = [
    # D3D's f32tof16 (and AMD's packHalf) truncate, and GLSL leaves the
    # rounding to the implementation. agx_nir_lower_f2f16_rtz lowers the
    # narrowing where the hardware cannot round toward zero.
    (('pack_half_2x16_split', a, b),
     ('pack_32_2x16_split', ('f2f16_rtz', a), ('f2f16_rtz', b))),
    (('pack_half_2x16_rtz_split', a, b),
     ('pack_32_2x16_split', ('f2f16_rtz', a), ('f2f16_rtz', b))),

    # We don't have 8-bit ALU, so we need to lower this. But if we lower it like
    # this, we can at least coalesce the pack_32_2x16_split and only pay the
    # cost of the iors and ishl. (u2u16 of 8-bit is assumed free.)
    (('pack_32_4x8_split', a, b, c, d),
     ('pack_32_2x16_split', ('ior', ('u2u16', a), ('ishl', ('u2u16', b), 8)),
                            ('ior', ('u2u16', c), ('ishl', ('u2u16', d), 8)))),

    # Recognize open-coded 4x8 -> 32-bit byte packing of zero-extended bytes
    # and lower identically to pack_32_4x8_split, avoiding << 16 / << 24 shift
    # immediates and halving live register width. Inner iors require
    # is_used_once so multi-use partial words do not stay live alongside the
    # rewritten 16-bit chain. Covers left-associative (including commuted
    # d<<24 | (c<<16 | (b<<8 | a))), balanced, and right-associative
    # a | (b<<8 | (c<<16 | d<<24)) trees.
    (('ior', ('ior(is_used_once)',
              ('ior(is_used_once)', ('u2u32', 'a@8'),
                                    ('ishl', ('u2u32', 'b@8'), 8)),
              ('ishl', ('u2u32', 'c@8'), 16)),
             ('ishl', ('u2u32', 'd@8'), 24)),
     ('pack_32_2x16_split', ('ior', ('u2u16', a), ('ishl', ('u2u16', b), 8)),
                            ('ior', ('u2u16', c), ('ishl', ('u2u16', d), 8)))),
    (('ior', ('ior(is_used_once)', ('u2u32', 'a@8'),
                                   ('ishl', ('u2u32', 'b@8'), 8)),
             ('ior(is_used_once)', ('ishl', ('u2u32', 'c@8'), 16),
                                   ('ishl', ('u2u32', 'd@8'), 24))),
     ('pack_32_2x16_split', ('ior', ('u2u16', a), ('ishl', ('u2u16', b), 8)),
                            ('ior', ('u2u16', c), ('ishl', ('u2u16', d), 8)))),
    (('ior', ('u2u32', 'a@8'),
             ('ior(is_used_once)',
              ('ishl', ('u2u32', 'b@8'), 8),
              ('ior(is_used_once)', ('ishl', ('u2u32', 'c@8'), 16),
                                    ('ishl', ('u2u32', 'd@8'), 24)))),
     ('pack_32_2x16_split', ('ior', ('u2u16', a), ('ishl', ('u2u16', b), 8)),
                            ('ior', ('u2u16', c), ('ishl', ('u2u16', d), 8)))),

    # A half taken from a word and narrowed again (u2u16(extract_u16(x, 1)),
    # as the cooperative matrix lowering builds an operand from a 32-bit
    # load) is the half itself. Without this the u2u32 of the rewrite below
    # stays: a 16-to-32-bit move and a split per half, which register
    # allocation turned into two moves per operand half.
    (('u2u16', ('u2u32', 'a@16')), a),
    (('u2u16', ('i2i32', 'a@16')), a),
    (('u2u16', ('u2u32', 'a@8')), ('u2u16', a)),
    (('u2u16', ('u2u8(is_used_once)', ('u2u32', 'a@16'))),
     ('u2u16', ('u2u8', a))),
    (('u2u16', ('u2u8(is_used_once)', ('i2i32', 'a@16'))),
     ('u2u16', ('u2u8', a))),

    # Extracting byte 1 of a 32-bit word into a 16-bit integer via
    # u2u16(u2u8(x >> 8)) maps directly to shifting the low 16-bit half right
    # by 8 (leaving u2f32(u2u8(...)) untouched for normflt_agx3 byte-pair
    # unpacking).
    (('u2u16', ('u2u8(is_used_once)', ('ushr(is_used_once)', 'a@32', 8))),
     ('ushr', ('unpack_32_2x16_split_x', a), 8)),
    (('iand', ('ushr', 'a@16', 8), 0xff), ('ushr', a, 8)),

    # Keep 16-bit-truncated ORs with a widened 16-bit operand in 16-bit so
    # LUT/shared-memory indices do not widen to 32-bit only to truncate back.
    (('u2u16', ('ior(is_used_once)', ('u2u32', 'a@16'), 'b@32')),
     ('ior', a, ('u2u16', b))),

    (('extract_u16', 'a@32', 0), ('u2u32', ('unpack_32_2x16_split_x', a))),
    (('extract_u16', 'a@32', 1), ('u2u32', ('unpack_32_2x16_split_y', a))),
    (('extract_i16', 'a@32', 0), ('i2i32', ('unpack_32_2x16_split_x', a))),
    (('extract_i16', 'a@32', 1), ('i2i32', ('unpack_32_2x16_split_y', a))),

    # For optimizing extract->convert sequences for unpack/pack norm
    (('u2f32', ('u2u32', a)), ('u2f32', a)),
    (('i2f32', ('i2i32', a)), ('i2f32', a)),

    # A value zero-extended from 8 or 16 bits is non-negative as a signed
    # integer, so its signed conversion is the unsigned conversion of the
    # narrow value, which reads the half register directly instead of
    # widening it first (SPIR-V's OpUConvert of a byte, then OpConvertSToF).
    # Only for a byte loaded on its own: one taken from a word, a four-byte
    # load included, converts better through the word (fold_ubyte_to_float,
    # fold_w8_word_unpack()).
    (('i2f32', ('u2u32', 'a@8(is_scalar_intrinsic_result)')), ('u2f32', a)),
    (('i2f32', ('u2u32', 'a@16')), ('u2f32', a)),
    (('i2f16', ('u2u16', 'a@8(is_scalar_intrinsic_result)')), ('u2f16', a)),

    # Chew through some 8-bit before the backend has to deal with it
    (('f2u8', a), ('u2u8', ('f2u16', a))),
    (('f2i8', a), ('u2u8', ('f2i16', a))),

    # Duplicated from nir_opt_algebraic since this pattern is generated by our
    # bounds checking optimization which needs to run relatively late.
    (('unpack_64_2x32_split_x', ('pack_64_2x32_split', a, b)), a),
    (('unpack_64_2x32_split_y', ('pack_64_2x32_split', a, b)), b),
]

# Vulkan leaves the rounding of a float to bfloat16 conversion to the
# implementation unless it has an FPRoundingMode decoration (spirv_to_nir
# builds those from integer operations, so f2bf is never decorated), and the
# shared lower_bfloat16_conversions rule truncates. Round to nearest even
# instead, as constant folding of f2bf does (_mesa_float_to_bfloat16_bits_rte):
# add 0x7fff plus the lowest kept bit and keep the high half. A NaN would carry
# into the exponent or the sign, so it keeps its sign and top payload bits and
# becomes quiet. Only bf2f is left to the shared rule, which is exact.
lower_f2bf_rtne = [
    (('f2bf', 'a@32'),
     ('bcsel', ('fneu(preserve_nan_inf)', a, a),
               ('ior', ('unpack_32_2x16_split_y', a), 0x40),
               ('unpack_32_2x16_split_y',
                ('iadd', ('iadd', a, 0x7fff), ('iand', ('ushr', a, 16), 1))))),
]

# Exact bf16 -> f32 widening (zero-pad low 16 bits), used when f2bf stays native
# in NIR instead of running the shared lower_bfloat16_conversions rule.
lower_bf2f = [
    (('bf2f', 'a@16'), ('pack_32_2x16_split', 0, a)),
]

# Lower scalarized bfloat16 dot-product multiply/FMA ops (emitted from
# nir_op_bfdot* by nir_lower_alu_to_scalar) to exact FP32 arithmetic wrapped in
# bf2f/f2bf, which then follows the target encoding's bf2f/f2bf lowering.
lower_bf_alu = [
    (('bfmul', 'a@16', 'b@16'),
     ('f2bf', ('fmul', ('bf2f', a), ('bf2f', b)))),
    (('bffma', 'a@16', 'b@16', 'c@16'),
     ('f2bf', ('ffma', ('bf2f', a), ('bf2f', b), ('bf2f', c)))),
]

lower_selects = []
for T, sizes, one in [('f', [16, 32], 1.0),
                      ('i', [8, 16, 32], 1),
                      ('b', [32], -1)]:
    for size in sizes:
        lower_selects.extend([
            ((f'b2{T}{size}', ('inot', 'a@1')), ('bcsel', a, 0, one)),
            ((f'b2{T}{size}', 'a@1'), ('bcsel', a, one, 0)),
        ])

# Rewriting bcsel(a || b, ...) in terms of bcsel(a, ...) and bcsel(b, ...) lets
# our rules to fuse compare-and-select do a better job, assuming that a and b
# are comparisons themselves.
#
# This needs to be a separate pass that runs after lower_selects, in order to
# pick up patterns like b2f32(iand(...))
opt_selects = [
        # Select the sign directly. The extra non-equality check around
        # the result only rejects equal inputs, where both ordered tests
        # are false and the result is already +0.0. Keep both ordered
        # comparisons so that unordered inputs still produce +0.0.
        (('bcsel', ('fneu', 'a@32', b),
          ('i2f32(is_used_once)', ('isub@32(is_used_once)',
           ('bcsel(is_used_once)', ('flt', a, b), 1, 0),
           ('bcsel(is_used_once)', ('flt', b, a), 1, 0))), 0),
         ('bcsel', ('flt(preserve_nan_inf)', a, b), 1.0,
          ('bcsel', ('flt(preserve_nan_inf)', b, a), -1.0, 0.0))),

        # Direct condition dominance in nested selects (only when the
        # rewritten intermediate select becomes dead, avoiding live-range
        # extension).
        (('bcsel', a, ('bcsel(is_used_once)', a, b, c), d), ('bcsel', a, b, d)),
        (('bcsel', a, b, ('bcsel(is_used_once)', a, c, d)), ('bcsel', a, b, d)),
        (('bcsel', a, c, ('bcsel(is_used_once)', b, ('bcsel', a, 'x', d), e)),
         ('bcsel', a, c, ('bcsel', b, d, e))),
        (('bcsel', a, c, ('bcsel(is_used_once)', b, d, ('bcsel', a, 'x', e))),
         ('bcsel', a, c, ('bcsel', b, d, e))),
        (('bcsel', a, ('bcsel(is_used_once)', b, ('bcsel', a, c, 'x'), d), e),
         ('bcsel', a, ('bcsel', b, c, d), e)),
        (('bcsel', a, ('bcsel(is_used_once)', b, d, ('bcsel', a, c, 'x')), e),
         ('bcsel', a, ('bcsel', b, d, c), e)),

        # Collapse selects whose boolean condition (ior/iand or boolean bcsel)
        # shares a predicate with an arm select, provided every use of the
        # boolean condition collapses so it becomes dead.
        (('bcsel', ('ior(agx_bcsel_cond_collapses)', a, b), ('bcsel(is_used_once)', a, c, d), e),
         ('bcsel', a, c, ('bcsel', b, d, e))),
        (('bcsel', ('ior(agx_bcsel_cond_collapses)', a, b), c, ('bcsel(is_used_once)', a, d, e)),
         ('bcsel', a, c, ('bcsel', b, c, e))),
        (('bcsel', ('bcsel(agx_bcsel_cond_collapses)', a, True, b), ('bcsel(is_used_once)', a, c, d), e),
         ('bcsel', a, c, ('bcsel', b, d, e))),
        (('bcsel', ('bcsel(agx_bcsel_cond_collapses)', a, True, b), c, ('bcsel(is_used_once)', a, d, e)),
         ('bcsel', a, c, ('bcsel', b, c, e))),
        (('bcsel', ('bcsel(agx_bcsel_cond_collapses)', a, b, True), ('bcsel(is_used_once)', a, c, d), e),
         ('bcsel', a, ('bcsel', b, c, e), d)),
        (('bcsel', ('bcsel(agx_bcsel_cond_collapses)', a, b, True), c, ('bcsel(is_used_once)', a, d, e)),
         ('bcsel', a, ('bcsel', b, c, d), c)),
        (('bcsel', ('iand(agx_bcsel_cond_collapses)', a, b), ('bcsel(is_used_once)', a, c, d), e),
         ('bcsel', a, ('bcsel', b, c, e), e)),
        (('bcsel', ('iand(agx_bcsel_cond_collapses)', a, b), c, ('bcsel(is_used_once)', a, d, e)),
         ('bcsel', a, ('bcsel', b, c, d), e)),
        (('bcsel', ('bcsel(agx_bcsel_cond_collapses)', a, b, False), ('bcsel(is_used_once)', a, c, d), e),
         ('bcsel', a, ('bcsel', b, c, e), e)),
        (('bcsel', ('bcsel(agx_bcsel_cond_collapses)', a, b, False), c, ('bcsel(is_used_once)', a, d, e)),
         ('bcsel', a, ('bcsel', b, c, d), e)),
        (('bcsel', ('bcsel(agx_bcsel_cond_collapses)', a, False, b), ('bcsel(is_used_once)', a, c, d), e),
         ('bcsel', a, e, ('bcsel', b, d, e))),
        (('bcsel', ('bcsel(agx_bcsel_cond_collapses)', a, False, b), c, ('bcsel(is_used_once)', a, d, e)),
         ('bcsel', a, d, ('bcsel', b, c, e))),

        # Hoist single-use negation out of select trees to cut live values and
        # let the final negation fold into a downstream add/sub.
        (('bcsel', a, ('ineg(is_used_once)', b), ('ineg(is_used_once)', c)),
         ('ineg', ('bcsel', a, b, c))),
        (('bcsel', a, ('u2u32', 'b@8'), ('u2u32', 'c@8')),
         ('u2u32', ('bcsel', a, b, c))),
        (('bcsel', a, ('u2u32', 'b@16'), ('u2u32', 'c@16')),
         ('u2u32', ('bcsel', a, b, c))),

        (('bcsel', ('ior(is_used_once)', ('inot', a), b), c, d),
         ('bcsel', a, ('bcsel', b, c, d), c)),

        (('bcsel', ('ior(is_used_once)', a, b), c, d),
         ('bcsel', a, c, ('bcsel', b, c, d))),

        (('bcsel', ('iand(is_used_once)', ('inot', a), b), c, d),
         ('bcsel', a, d, ('bcsel', b, c, d))),

        (('bcsel', ('iand(is_used_once)', a, b), c, d),
         ('bcsel', a, ('bcsel', b, c, d), d)),

]

# When the ior/iand is used multiple times, we can instead fuse the other way.
# Prefer placing a fusable comparison on the bcsel condition when the other
# operand is not a fusable comparison (e.g. an accumulated bcsel/ior chain),
# so `acc || (x < bound)` lowers to one icmpsel/fcmpsel instead of two.
opt_selects.extend([
        (('iand', ('inot', 'a@1(agx_is_fusable_cmp)'), 'b@1(agx_is_not_fusable_cmp)'),
         ('bcsel', a, False, b)),
        (('iand', 'a@1(agx_is_fusable_cmp)', 'b@1(agx_is_not_fusable_cmp)'),
         ('bcsel', a, b, False)),

        (('ior', ('inot', 'a@1(agx_is_fusable_cmp)'), 'b@1(agx_is_not_fusable_cmp)'),
         ('bcsel', a, b, True)),
        (('ior', 'a@1(agx_is_fusable_cmp)', 'b@1(agx_is_not_fusable_cmp)'),
         ('bcsel', a, True, b)),

        (('iand', ('inot', 'a@1'), b), ('bcsel', a, False, b)),
        (('iand', 'a@1', b), ('bcsel', a, b, False)),

        (('ior', ('inot', 'a@1'), b), ('bcsel', a, b, True)),
        (('ior', 'a@1', b), ('bcsel', a, True, b)),
])

# Rewriting fneg to ixor costs a uniform but lets us CSE the bcsel if this is
# applied to a whole vector, hence the has_multiple_uses heuristic.
opt_selects.extend([
        (('bcsel', 'a(has_multiple_uses)', ('fneg(is_used_once)', 'b@32'), b),
         ('ixor', b, ('bcsel', a, 1 << 31, 0))),

        (('bcsel', 'a(has_multiple_uses)', b, ('fneg(is_used_once)', 'b@32')),
         ('ixor', b, ('bcsel', a, 0, 1 << 31))),
])

# nir_opt_algebraic canonicalizes the top byte and halfword to extracts
# before we see the pair of complementary shifts.
fuse_extr = [
    (('ior', ('extract_u16(is_used_once)', 'a@32', 1),
             ('ishl(is_used_once)', 'b@32', 16)),
     ('extr_agx', a, b, 16, 0)),
    (('ior', ('extract_u8(is_used_once)', 'a@32', 3),
             ('ishl(is_used_once)', 'b@32', 8)),
     ('extr_agx', a, b, 24, 0)),
]
for start in range(32):
    fuse_extr.extend([
        (('ior', ('ushr', 'a@32', start), ('ishl', 'b@32', 32 - start)),
         ('extr_agx', a, b, start, 0)),
    ])

# ushr uses only the low 5 bits of its count (SM5 semantics), and the main
# nir_opt_algebraic has already stripped explicit masks on that basis. Fuse to
# ubfe, not ubitfield_extract: ubfe is defined to take its offset and width
# modulo 32, which is exactly ushr's behaviour, so the fused form cannot be
# poisoned by a later pass reasoning about an out-of-range bitfield_extract.
#
# The hardware is the part that does not wrap: bfeil reads zero for an offset
# >= 32, and lower_sm5_shift runs after this pass, so a ushr consumed here is
# never masked by it. Keep an explicit modulo unless the count is a constant
# already in range; it costs nothing, because it CSEs with the mask the shader
# had before the fusion.
fuse_ubfe = []
for bits in range(1, 32):
    fuse_ubfe.extend([
        (('iand', ('ushr', 'a@32', '#b(is_ult_32)'), (1 << bits) - 1),
         ('ubfe', a, b, bits)),
        (('iand', ('ushr', 'a@32', 'b(is_not_const)'), (1 << bits) - 1),
         ('ubfe', a, ('iand', b, 31), bits)),
    ])

fold_byte_swap = [
    (('ior', ('ushr(is_used_once)', 'a@32', 24),
             ('ior(is_used_once)',
                ('iand(is_used_once)', ('ushr(is_used_once)', a, 8), 0xff00),
                ('ior(is_used_once)', ('ishl(is_used_once)', a, 24),
                   ('iand(is_used_once)', ('ishl(is_used_once)', a, 8), 0xff0000)))),
     ('ior', ('iand', ('extr_agx', a, a, 8, 0), 0xff00ff00),
             ('iand', ('extr_agx', a, a, 24, 0), 0x00ff00ff))),
]

# (x * y) + s = (x * y) + (s << 0)
def imad(x, y, z):
    return ('imadshl_agx', x, y, z, 0)

# (x * y) - s = (x * y) - (s << 0)
def imsub(x, y, z):
    return ('imsubshl_agx', x, y, z, 0)

# x + (y << s) = (x * 1) + (y << s)
def iaddshl(x, y, s):
    return ('imadshl_agx', x, 1, y, s)

# x - (y << s) = (x * 1) - (y << s)
def isubshl(x, y, s):
    return ('imsubshl_agx', x, 1, y, s)

fuse_imad = [
    # Reassociate imul+iadd chain in order to fuse imads. This pattern comes up
    # in compute shader lowering.
    (('iadd', ('iadd(is_used_once)', ('imul(is_used_once)', a, b),
              ('imul(is_used_once)', c, d)), e),
     imad(a, b, imad(c, d, e))),

    # Cancel (a * c) + ((b + a * d) << s) == (b << s) when c + (d << s) == 0
    # mod 2^32, e.g. 2D cooperative tile loads ((i / W) * (W << s) + (i % W) << s).
    (('imadshl_agx@32(agx_is_cancelling_imadshl32)', 'a@32', '#c',
      ('imadshl_agx@32', 'a@32', '#d', 'b@32', 0), 0),
     'b'),
    (('imadshl_agx@32(agx_is_cancelling_imadshl32)', 'a@32', '#c',
      ('imadshl_agx@32', 'a@32', '#d', 'b@32', 0), '#s'),
     ('ishl', 'b', 's')),

    # Fuse regular imad
    (('iadd', ('imul(is_used_once)', a, b), c), imad(a, b, c)),
    (('isub', ('imul(is_used_once)', a, b), c), imsub(a, b, c)),
]

for s in range(1, 5):
    fuse_imad += [
        # Definitions
        (('iadd', a, ('ishl(is_used_once)', b, s)), iaddshl(a, b, s)),
        (('isub', a, ('ishl(is_used_once)', b, s)), isubshl(a, b, s)),

        # ineg(x) is 0 - x
        (('ineg', ('ishl(is_used_once)', b, s)), isubshl(0, b, s)),

        # Definitions
        (imad(a, b, ('ishl(is_used_once)', c, s)), ('imadshl_agx', a, b, c, s)),
        (imsub(a, b, ('ishl(is_used_once)', c, s)), ('imsubshl_agx', a, b, c, s)),

        # The above but after the below shift lowering
        (('iadd', a, ('imadshl_agx(is_used_once)', 0, 1, c, s)), iaddshl(a, c, s)),
        (('isub', a, ('imadshl_agx(is_used_once)', 0, 1, c, s)), isubshl(a, c, s)),
        (imad(a, b, ('imadshl_agx(is_used_once)', 0, 1, c, s)), ('imadshl_agx', a, b, c, s)),
        (imsub(a, b, ('imadshl_agx(is_used_once)', 0, 1, c, s)), ('imsubshl_agx', a, b, c, s)),

        # a + (a << s) = a + a * (1 << s) = a * (1 + (1 << s))
        (('imul', a, 1 + (1 << s)), iaddshl(a, a, s)),

        # a - (a << s) = a - a * (1 << s) = a * (1 - (1 << s))
        (('imul', a, 1 - (1 << s)), isubshl(a, a, s)),

        # a - (a << s) = a * (1 - (1 << s)) = -(a * (1 << s) - 1)
        (('ineg', ('imul(is_used_once)', a, (1 << s) - 1)), isubshl(a, a, s)),

        # Fold a shifted add of a product with a shared or small-constant
        # stride: a + ((y * stride) << s) == y * (stride << s) + a (exact mod
        # 2^32). After CSE merges (stride << s), each tap becomes one imad
        # instead of imul + shifted iadd.
        (('imadshl_agx@32', 'a@32', 1,
          ('imul@32(is_used_once)', 'y@32',
           'stride@32(agx_is_shared_imadshl_stride)'), s),
         imad('y', ('ishl', 'stride', s), 'a')),

        # Distribute small constant shift over an add with a shared base so
        # CSE merges (a << s) and each tap becomes a single iaddshl.
        (('ishl@32', ('iadd@32(is_used_once)', 'a@32(agx_is_shared_shift_base)', 'b@32'), s),
         iaddshl(('ishl', a, s), b, s)),

        # iadd is SCIB, general shfit is IC (slower)
        (('ishl', a, s), iaddshl(0, a, s)),
    ]

# If the above rules failed, we have a large constant shift on the IC unit.
# Might as well fuse an add to form an imad, if we're on the IC anyway.
fuse_imad += [
    (('iadd', a, ('ishl(is_used_once)', b, '#c')), imad(b, ('ishl', 1, c), a)),
]

# A value added twice is one shifted add: reassociation groups the duplicated
# sources of a chain as x + (y + y), an accumulation it leaves alone adds
# them in turn as (x + y) + y.
fuse_doubled_add = [
    (('iadd', 'a@32', ('iadd(is_used_once)', 'b@32', b)), iaddshl(a, b, 1)),
    (('iadd', ('iadd(is_used_once)', 'a@32', 'b@32'), b), iaddshl(a, b, 1)),
]

# Discard lowering generates this pattern, clean it up
ixor_bcsel = [
   (('ixor', ('bcsel', a, '#b', '#c'), '#d'),
    ('bcsel', a, ('ixor', b, d), ('ixor', c, d))),
]

# The main NIR optimizer works on imul, not iadd. We need just enough patterns
# for amul to let us fuse lea.
cleanup_amul = [
   # Neither operation overflows so we can keep the amul.
   (('amul', ('amul', a, '#b'), '#c'), ('amul', a, ('imul', b, c))),

   # Result of u2u64 has zero in upper half, so the shift doesn't overflow, so
   # neither multiplication overflows.
   (('amul', ('ishl', ('u2u64', 'a@32'), '#b(is_ult_32)'), '#c'),
    ('amul', ('u2u64', a), ('ishl', c, b))),

   # We depending on simplifying this.
   (('iadd', a, 0), a),
]

# Word/element index from byte offset: (x >> s) * 2^s == x & ~((1 << s) - 1).
# Exact in both 32-bit and 64-bit arithmetic (never overflows 32 bits) and lets
# nir_opt_algebraic push the mask past aligned constant adds so CSE shares one
# masked base across ByteAddressBuffer / structured buffer field reads.
for s in range(1, 32):
    cleanup_amul.append((('amul', ('ushr', 'a@32', s), 1 << s),
                         ('iand', a, (~((1 << s) - 1)) & 0xffffffff)))

fuse_lea = []

# Handle 64-bit address arithmetic (OpenCL)
for s in range(1, 5):
    pot = 1 << s

    fuse_lea += [
        # A + (#b + c) 2^s = (A + c 2^s) + #b 2^s
        (('iadd', 'a@64', ('amul', pot, ('iadd', '#b(is_upper_half_zero)', ('u2u64', 'c@32')))),
         ('ulea_agx', ('ulea_agx', a, c, s), ('u2u32', b), s)),

        # A + (B + c) 2^s = (A + B 2^s) + c 2^s
        (('iadd', 'a@64', ('amul', ('iadd', 'b@64', ('i2i64', 'c@32')), pot)),
         ('ilea_agx', ('iadd', a, ('ishl', b, s)), c, s)),

        # A + 2^s (B + (C + d)) = (A + (B + C)2^s) + d 2^s
        (('iadd', 'a@64', ('amul', ('iadd', 'b@64',
                                   ('iadd', 'c@64', ('u2u64', 'd@32'))), pot)),
         ('ulea_agx', ('iadd', a, ('ishl', ('iadd', b, c), s)), d, s)),
    ]

    for sgn in ["u", "i"]:
        upconv = f'{sgn}2{sgn}64'
        lea = f'{sgn}lea_agx'

        fuse_lea += [
            # Basic pattern match
            (('iadd', 'a@64', ('amul', (upconv, 'b@32'), pot)), (lea, a, b, s)),
            (('iadd', 'a@64', ('ishl', (upconv, 'b@32'), s)), (lea, a, b, s)),
        ]

# Handle relaxed 32-bit address arithmetic (OpenGL, Vulkan)
for s_ in range(1, 5):
    # Iterate backwards
    s = 5 - s_

    v = 1 << s
    is_mult = f'(is_unsigned_multiple_of_{v})'
    is_mult_below_2g = f'(is_unsigned_multiple_of_{v}_below_2g)'

    fuse_lea += [
        # A + b * s = A + B * s with relaxed multiply
        (('iadd', 'a@64', ('u2u64', ('amul', 'b@32', v))),
         ('ulea_agx', a, b, s)),

        # A + (b * c 2^s) = A + (b * c) 2^s with relaxed multiply
        (('iadd', 'a@64', ('u2u64', ('amul', 'b@32', f'#c{is_mult}'))),
         ('ulea_agx', a, ('imul', b, ('ushr', c, s)), s)),

        # A + (b + c d) = A + ((b + c d) / 2^s) 2^s with relaxation, for b and
        # d multiples of 2^s.
        #
        # The offset is the 32-bit sum X = (b + c d) mod 2^32, zero-extended;
        # amul does not wrap. With unsigned shifts,
        #
        #   X / 2^s = ((b >> s) + c (d >> s)) mod 2^(32 - s)
        #
        # because 2^s ((b >> s) + c (d >> s)) = b + c d exactly. When b is below
        # 2^31 the sum wraps only for an offset past 4 GiB, outside every buffer,
        # so the mod is free. A larger b is either an offset past 2 GiB or a
        # negative one, b - 2^32 (buf[i - 1]); there the sum wraps, so mask it.
        (('iadd', 'a@64', ('u2u64', ('iadd', f'#b{is_mult_below_2g}',
                                     ('amul', 'c@32', f'#d{is_mult}')))),
         ('ulea_agx', a, ('iadd', ('ushr', b, s),
                                  ('amul', 'c@32', ('ushr', d, s))), s)),
        (('iadd', 'a@64', ('u2u64', ('iadd', f'#b{is_mult}',
                                     ('amul', 'c@32', f'#d{is_mult}')))),
         ('ulea_agx', a, ('iand', ('iadd', ('ushr', b, s),
                                           ('amul', 'c@32', ('ushr', d, s))),
                                  (1 << (32 - s)) - 1), s)),
    ]

# 8-bit rules are lowest precedence since we really like to fuse shifts
fuse_lea += [
    (('iadd', a, ('u2u64', 'b@32')), ('ulea_agx', a, b, 0)),
    (('iadd', a, ('i2i64', 'b@32')), ('ilea_agx', a, b, 0)),

    (('iadd', a, ('iadd', ('u2u64', 'b@32'), c)),
     ('ulea_agx', ('iadd', a, c), b, 0)),
    (('iadd', a, ('iadd', ('i2i64', 'b@32'), c)),
     ('ilea_agx', ('iadd', a, c), b, 0)),
]

# After lowering address arithmetic, the various address arithmetic opcodes are
# no longer useful. Lower them to regular arithmetic to let nir_opt_algebraic
# take over.
lower_lea = [
    (('amul', a, b), ('imul', a, b)),
    (('ulea_agx', a, b, c), ('iadd', a, ('ishl', ('u2u64', b), c))),
    (('ilea_agx', a, b, c), ('iadd', a, ('ishl', ('i2i64', b), c))),
]

# A fragment's integer pixel coordinate round trip: the 16-bit coordinate
# converted to float, offset to the pixel centre and truncated back. Exact for
# every 16-bit value (17 significant bits fit fp32), so fold it to the integer.
fold_pixel_coord = [
    (('f2u32', ('fadd', ('u2f32', 'a@16'), 0.5)), ('u2u32', a)),
    (('f2i32', ('fadd', ('u2f32', 'a@16'), 0.5)), ('u2u32', a)),
    (('f2u32_sat', ('fadd', ('u2f32', 'a@16'), 0.5)), ('u2u32', a)),
    (('f2i32_sat', ('fadd', ('u2f32', 'a@16'), 0.5)), ('u2u32', a)),
]

# Normalized device coordinates of a pixel centre, (x + 0.5) * scale + bias:
# scale the half with the constants. x is an integer, so the addition this
# saves was exact below 2^23. An infinite scale times x = 0 would be NaN.
fold_pixel_center = [
    (('~fadd(nnan,ninf)', ('~fmul(is_used_once,nnan,ninf)',
                           ('~fadd(is_used_once,nnan,ninf)',
                            'a@32(is_integral)', 0.5), b), '#c'),
     ('fadd', ('fmul', a, b), ('fadd', ('fmul', b, 0.5), c))),
]

# AGX_G17P_EXTRACT16_BFE: nir_opt_algebraic turns `x >> 16` into
# extract_u16(x, 1), so the generic iand(ushr(a, b), mask) -> ubfe fusion never
# sees `(x >> 16) & mask`; the late lowering then produces
# u2u32(unpack_32_2x16_split_y(x)) & mask, which the G17P backend emits as a
# half copy, a half-to-word copy/clear pair, an ldimm and an AND (five
# instructions in the throughput fragment's exit block). A constant-width
# extract of bits [16, 16 + n) is the same value for every n < 16.
fold_extract16_bfe = []
for bits in range(1, 16):
    fold_extract16_bfe.extend([
        (('iand', ('extract_u16', 'a@32', 1), (1 << bits) - 1),
         ('ubitfield_extract', a, 16, bits)),
        (('iand', ('u2u32', ('unpack_32_2x16_split_y', 'a@32')), (1 << bits) - 1),
         ('ubitfield_extract', a, 16, bits)),
    ])

# Computing (2*b)*b first can overflow even when a - 2*a*b*b is finite.
# Multiplying a first bounds the intermediates when the final result is finite;
# keeping the factor of two in the final FMA also avoids overflow before the
# subtraction. Only reassociate non-precise FP32 operations with no shared
# intermediate. Run after the generic algebraic passes to preserve this order.
avoid_square_overflow = [
    (('~ffma@32', ('fneg', a),
      ('~fmul(is_used_once)', ('~fmul(is_used_once)', 2.0, b), b), a),
     ('ffma', -2.0, ('fmul', ('fmul', a, b), b), a)),
]

fold_aligned_bounds = []
for shift in (1, 2):
    size = 1 << shift
    for component in range(4):
        delta = component * size
        folded_offset = a if delta == 0 else ('iadd', a, delta)
        fold_aligned_bounds.append(
            (('ult(agx_has_reusable_bound_store_index)',
               ('iadd', ('iand', 'a@32', -size),
                              delta + size - 1), 'b@32'),
             ('ult', ('ushr', folded_offset, shift), ('ushr', b, shift))))

# D3D float-to-integer conversions saturate and map NaN to 0. DXVK spells them
# out as a conversion plus clamping selects. The hardware conversion already
# does exactly this (verified on AGX2 G14G and AGX3 for both signs of NaN,
# infinities and the boundaries). Fold into NIR's saturating conversions
# (f2i32_sat/f2u32_sat) so subsequent constant folding preserves saturation and
# NaN-to-zero semantics rather than treating out-of-range inputs as poison.
fold_d3d_float_to_int = [
    (('bcsel', ('fneu', 'a@32', a), 0,
      ('bcsel', ('flt', a, -2147483648.0), -0x80000000,
       ('bcsel', ('flt', 2147483520.0, a), 0x7fffffff, ('f2i32', a)))),
     ('f2i32_sat', a)),
    (('bcsel', ('flt', 4294967040.0, 'a@32'), 0xffffffff,
      ('f2u32', ('bcsel', ('fneu', a, a), 0.0, ('fmax', a, 0.0)))),
     ('f2u32_sat', a)),
    (('bcsel', ('flt', 4294967040.0, 'a@32'), 0xffffffff,
      ('f2u32', ('fmax', a, 0.0))),
     ('f2u32_sat', a)),
]

# Array layer lowering rounds and bounds the float before packing the layer.
# Every unsigned 16-bit value is exactly representable in binary32 and the
# upper clamp is redundant. Keep the integer directly when packing it back.
fold_u16_layer = [
    ((pack, ('f2u32', ('fmin_agx', ('u2f32', 'a@16'), 0x477fff00))), a)
    for pack in ('unpack_32_2x16_split_x', 'u2u16')
]

fold_u16_layer += [
    # Wider layers need the clamp but not the round trip: the conversion is
    # exact up to the bound and monotonic above it.
    (('f2u32', ('fmin_agx', ('u2f32', 'a@32'), 0x477fff00)),
     ('umin', a, 0xffff)),

    # Shaders that pick a cube face themselves select it among floats and then
    # convert it. Select among the integers instead.
    (('f2u32', ('bcsel(is_used_once)', a, 'b(agx_is_unsigned_select)',
                'c(agx_is_unsigned_select)')),
     ('bcsel', a, ('f2u32', b), ('f2u32', c))),
]

fold_selected_f2i32 = [
    (('bcsel@32(agx_selected_f2i32_controls_match)', 'a@1',
      ('f2i32(is_used_once)', 'b@32'), ('f2i32(is_used_once)', 'c@32')),
     ('f2i32', ('bcsel', a, b, c))),
]

# Contract inexact linear interpolation a*(1 - t) + b*t (and its FMA form
# ffma(1 - t, a, b*t)) into ffma(t, b - a, a), cutting 4 ops to 2 (fneg is a
# free source modifier on AGX3 f32add). Only non-exact (~) ops without
# SignedZeroInfNanPreserve (nnan,ninf,nsz) match, preserving precise /
# NoContraction and VK_KHR_shader_float_controls semantics.
# Bit-exact IEEE-754 finite/NaN/Inf predicate folding:
# - Ordered comparisons (flt/fge/feq) already return false for NaN, so ANDing
#   them with feq(x, x) (!isnan(x)) is redundant.
# - !isnan(x) && !isinf(x)  <==>  fabs(x) < +inf  (1 fcmp instead of 4-6 ops).
# - isnan(x) || isinf(x)    <==>  !(fabs(x) < +inf).
# - Vector !(any(isnan(v)) || any(isinf(v))) && c <==> all(|v| < +inf) && c.
# Every transform preserves exact NaN, +/-Inf, +/-0, and subnormal semantics.
opt_isfinite = [
    # Redundant feq(x, x) with ordered float comparisons
    (('bcsel', ('feq', 'x@32', 'x'), ('flt', 'x', 'y'), False), ('flt', 'x', 'y')),
    (('bcsel', ('feq', 'x@32', 'x'), ('flt', 'y', 'x'), False), ('flt', 'y', 'x')),
    (('bcsel', ('feq', 'x@32', 'x'), ('fge', 'x', 'y'), False), ('fge', 'x', 'y')),
    (('bcsel', ('feq', 'x@32', 'x'), ('fge', 'y', 'x'), False), ('fge', 'y', 'x')),
    (('bcsel', ('feq', 'x@32', 'x'), ('feq', 'x', 'y'), False), ('feq', 'x', 'y')),
    (('bcsel', ('flt', 'x@32', 'y'), ('feq', 'x', 'x'), False), ('flt', 'x', 'y')),
    (('bcsel', ('flt', 'y@32', 'x'), ('feq', 'x', 'x'), False), ('flt', 'y', 'x')),
    (('bcsel', ('fge', 'x@32', 'y'), ('feq', 'x', 'x'), False), ('fge', 'x', 'y')),
    (('bcsel', ('fge', 'y@32', 'x'), ('feq', 'x', 'x'), False), ('fge', 'y', 'x')),
    (('iand', ('feq', 'x@32', 'x'), ('flt', 'x', 'y')), ('flt', 'x', 'y')),
    (('iand', ('feq', 'x@32', 'x'), ('flt', 'y', 'x')), ('flt', 'y', 'x')),
    (('iand', ('feq', 'x@32', 'x'), ('fge', 'x', 'y')), ('fge', 'x', 'y')),
    (('iand', ('feq', 'x@32', 'x'), ('fge', 'y', 'x')), ('fge', 'y', 'x')),

    # Exact isfinite(x): (x == x) && (|x| != +inf)  <==>  |x| < +inf
    (('bcsel', ('feq', 'x@32', 'x'), ('fneu', ('fabs', 'x'), float('inf')), False),
     ('flt(preserve_nan_inf)', ('fabs(preserve_nan_inf)', 'x'), float('inf'))),
    (('bcsel', ('fneu', ('fabs', 'x@32'), float('inf')), ('feq', 'x', 'x'), False),
     ('flt(preserve_nan_inf)', ('fabs(preserve_nan_inf)', 'x'), float('inf'))),
    (('iand', ('feq', 'x@32', 'x'), ('fneu', ('fabs', 'x'), float('inf'))),
     ('flt(preserve_nan_inf)', ('fabs(preserve_nan_inf)', 'x'), float('inf'))),

    # Nested 3-way: (x == x) && (|x| != +inf) && c  <==>  (|x| < +inf) && c
    (('bcsel', ('feq', 'x@32', 'x'),
      ('bcsel', ('fneu', ('fabs', 'x'), float('inf')), 'c@1', False), False),
     ('bcsel', ('flt(preserve_nan_inf)', ('fabs(preserve_nan_inf)', 'x'), float('inf')), 'c', False)),
    (('bcsel', ('feq', 'x@32', 'x'),
      ('bcsel', 'c@1', ('fneu', ('fabs', 'x'), float('inf')), False), False),
     ('bcsel', ('flt(preserve_nan_inf)', ('fabs(preserve_nan_inf)', 'x'), float('inf')), 'c', False)),
    (('bcsel', ('fneu', ('fabs', 'x@32'), float('inf')),
      ('bcsel', ('feq', 'x', 'x'), 'c@1', False), False),
     ('bcsel', ('flt(preserve_nan_inf)', ('fabs(preserve_nan_inf)', 'x'), float('inf')), 'c', False)),
    (('bcsel', ('fneu', ('fabs', 'x@32'), float('inf')),
      ('bcsel', 'c@1', ('feq', 'x', 'x'), False), False),
     ('bcsel', ('flt(preserve_nan_inf)', ('fabs(preserve_nan_inf)', 'x'), float('inf')), 'c', False)),

    # Exact !isfinite(x): (|x| == +inf) || (x != x)  <==>  !(|x| < +inf)
    (('bcsel', ('feq', ('fabs', 'x@32'), float('inf')), True, ('fneu', 'x', 'x')),
     ('inot', ('flt(preserve_nan_inf)', ('fabs(preserve_nan_inf)', 'x'), float('inf')))),
    (('bcsel', ('fneu', 'x@32', 'x'), True, ('feq', ('fabs', 'x'), float('inf'))),
     ('inot', ('flt(preserve_nan_inf)', ('fabs(preserve_nan_inf)', 'x'), float('inf')))),
    (('ior', ('feq', ('fabs', 'x@32'), float('inf')), ('fneu', 'x', 'x')),
     ('inot', ('flt(preserve_nan_inf)', ('fabs(preserve_nan_inf)', 'x'), float('inf')))),
]

def _or_tree(items):
    t = items[-1]
    for it in reversed(items[:-1]):
        t = ('bcsel', it, True, t)
    return t

def _and_chain(items, tail):
    t = tail
    for it in reversed(items):
        t = ('bcsel', it, t, False)
    return t

for _vars in (('p@32', 'q@32'),
              ('p@32', 'q@32', 'r@32'),
              ('p@32', 'q@32', 'r@32', 's@32')):
    _raw = [v.split('@')[0] for v in _vars]
    _nan_t = _or_tree([('fneu', v, r) for v, r in zip(_vars, _raw)])
    _inf_t = _or_tree([('feq', ('fabs', r), float('inf')) for r in _raw])
    _fin_list = [('flt(preserve_nan_inf)', ('fabs(preserve_nan_inf)', r), float('inf')) for r in _raw]
    _all_fin_c = _and_chain(_fin_list, 'c')
    _any_bad = ('inot', _and_chain(_fin_list[:-1], _fin_list[-1]))
    opt_isfinite.extend([
        (('bcsel', _nan_t, False, ('bcsel', _inf_t, False, 'c@1')), _all_fin_c),
        (('bcsel', _inf_t, False, ('bcsel', _nan_t, False, 'c@1')), _all_fin_c),
        (('bcsel', _nan_t, True, _inf_t), _any_bad),
        (('bcsel', _inf_t, True, _nan_t), _any_bad),
    ])

# Simplify texel-snap fract cancellation:
#   (a*b + f) - ((a*b + e) - d)  -->  d + (f - e)
#   (a + c) - (b + c)            -->  a - b  (finite #c, at least one add single-use)
opt_ffma_offset_cancel = [
    (('~fadd(nnan,ninf,nsz)',
      ('fneg', ('~fadd(nnan,ninf,nsz)', ('~ffma(nnan,ninf,nsz)', 'a@32', 'b@32', '#e'), ('fneg', 'd@32'))),
      ('~ffma(nnan,ninf,nsz)', 'a', 'b', '#f')),
     ('fadd', 'd', ('fsub', 'f', 'e'))),
    (('~fadd(nnan,ninf,nsz)',
      ('fneg', ('~fadd(nnan,ninf,nsz)', ('fneg', 'd@32'), ('~ffma(nnan,ninf,nsz)', 'a@32', 'b@32', '#e'))),
      ('~ffma(nnan,ninf,nsz)', 'a', 'b', '#f')),
     ('fadd', 'd', ('fsub', 'f', 'e'))),
    (('~fadd(nnan,ninf,nsz)',
      ('~fadd(is_used_once,nnan,ninf,nsz)', 'a', '#c(agx_is_finite_float_const)'),
      ('fneg', ('~fadd(nnan,ninf,nsz)', 'b', '#c'))),
     ('fadd', 'a', ('fneg', 'b'))),
    (('~fadd(nnan,ninf,nsz)',
      ('~fadd(nnan,ninf,nsz)', 'a', '#c(agx_is_finite_float_const)'),
      ('fneg', ('~fadd(is_used_once,nnan,ninf,nsz)', 'b', '#c'))),
     ('fadd', 'a', ('fneg', 'b'))),
]

# x + (c ? -s : s) -> ffma(s, c ? -1.0 : 1.0, x). Selects have no source
# negation, so the negated arm costs an instruction. Octahedral normal decoding
# shares one negation between two selects, so it may have several uses.
#
# Multiplying by +/-1.0 is exact and applies the sign to zeros and infinities
# too, so the FMA rounds the same sum as the FADD. A sum of two floats in the
# subnormal range is exact, so it does not matter whether tininess is detected
# before or after rounding. This needs no fast-math flags, and holds after the
# rounding mode and denormal lowerings.
fuse_sign_select = []
for sign, arms in [(-1.0, (('fneg', b), b)), (1.0, (b, ('fneg', b)))]:
    select = ('bcsel(is_used_once)', c, *arms)
    fuse_sign_select += [
        (('fadd@32', a, select), ('ffma', b, ('bcsel', c, sign, -sign), a)),
        (('fadd@32', a, ('fneg(is_used_once)', select)),
         ('ffma', b, ('bcsel', c, -sign, sign), a)),
    ]

opt_flrp_contract = [
    (('~ffma(nnan,ninf,nsz)',
      ('~fadd(nnan,ninf,nsz)', 1.0, ('fneg', 't')), 'a',
      ('~fmul(is_used_once,nnan,ninf,nsz)', 't', 'b')),
     ('ffma', 't', ('fadd', 'b', ('fneg', 'a')), 'a')),
    (('~fadd(nnan,ninf,nsz)',
      ('~fmul(is_used_once,nnan,ninf,nsz)',
       ('~fadd(nnan,ninf,nsz)', 1.0, ('fneg', 't')), 'a'),
      ('~fmul(is_used_once,nnan,ninf,nsz)', 't', 'b')),
     ('ffma', 't', ('fadd', 'b', ('fneg', 'a')), 'a')),
]

# A sign-extended byte converted to float: (x << (24 - 8k)) >> 24 is three
# instructions on M5 (insert, arithmetic shift, word conversion). int2flt has a
# signed-byte form that reads the low eight bits of a half register, so convert
# the byte from the half that holds it: free for bytes 0 and 2 of a word, one
# 16-bit shift for bytes 1 and 3 of a word. The emitter feeds the conversion
# the u2u8's source directly (agx_emit_alu, i2f of an 8-bit value).
fold_byte_to_float = []
for conv in ['i2f32', 'i2f16']:
    fold_byte_to_float.extend([
        ((conv, ('ishr', ('ishl', ('u2u32', 'a@16'), 24), 24)),
         (conv, ('u2u8', a))),
        ((conv, ('ishr', ('ishl', ('u2u32', 'a@16'), 16), 24)),
         (conv, ('u2u8', ('ushr', a, 8)))),
        # nir_opt_algebraic canonicalizes ishl(u2u32(a@16), 16) to this.
        ((conv, ('ishr', ('pack_32_2x16_split', 0, 'a@16'), 24)),
         (conv, ('u2u8', ('ushr', a, 8)))),
        ((conv, ('ishr', ('ishl', 'a@32', 24), 24)),
         (conv, ('u2u8', ('unpack_32_2x16_split_x', a)))),
        ((conv, ('ishr', ('ishl', 'a@32', 16), 24)),
         (conv, ('u2u8', ('ushr', ('unpack_32_2x16_split_x', a), 8)))),
        ((conv, ('ishr', ('ishl', 'a@32', 8), 24)),
         (conv, ('u2u8', ('unpack_32_2x16_split_y', a)))),
        ((conv, ('ibitfield_extract', 'a@32', 0, 8)),
         (conv, ('u2u8', ('unpack_32_2x16_split_x', a)))),
        ((conv, ('ibitfield_extract', 'a@32', 8, 8)),
         (conv, ('u2u8', ('ushr', ('unpack_32_2x16_split_x', a), 8)))),
        ((conv, ('ibitfield_extract', 'a@32', 16, 8)),
         (conv, ('u2u8', ('unpack_32_2x16_split_y', a)))),
    ])

# The same for unsigned bytes 0 and 2 of a word ((x >> 8k) & 0xff: an AND or
# a bitfield extract, then a word conversion), into the unsigned-byte form of
# int2flt (float32 results only). Bytes 1 and 3 cost two either way.
fold_ubyte_to_float = [
    (('u2f32', ('iand', ('u2u32', 'a@16'), 0xff)), ('u2f32', ('u2u8', a))),
    (('u2f32', ('iand', 'a@32', 0xff)),
     ('u2f32', ('u2u8', ('unpack_32_2x16_split_x', a)))),
    (('u2f32', ('iand', ('ushr', 'a@32', 16), 0xff)),
     ('u2f32', ('u2u8', ('unpack_32_2x16_split_y', a)))),
    (('u2f32', ('ubitfield_extract', 'a@32', 0, 8)),
     ('u2f32', ('u2u8', ('unpack_32_2x16_split_x', a)))),
    (('u2f32', ('ubitfield_extract', 'a@32', 16, 8)),
     ('u2f32', ('u2u8', ('unpack_32_2x16_split_y', a)))),
]

# lower_pack builds words out of halves, often where the shader takes the halves
# apart again, or merges them itself: D3D's f32tof16(x) | (f32tof16(y) << 16)
# is two packs with a zero half and an or. Nothing folded these, because
# nir_opt_algebraic does not run after the late lowering.
cleanup_pack = [
    (('unpack_32_2x16_split_x', ('pack_32_2x16_split', 'a@16', 'b@16')), a),
    (('unpack_32_2x16_split_y', ('pack_32_2x16_split', 'a@16', 'b@16')), b),
    (('unpack_32_2x16_split_x', ('u2u32', 'a@16')), a),
    (('unpack_32_2x16_split_y', ('u2u32', 'a@16')), 0),

    (('ior', ('pack_32_2x16_split', 'a@16', 0), ('pack_32_2x16_split', 0, 'b@16')),
     ('pack_32_2x16_split', a, b)),
    (('ior', ('u2u32', 'a@16'), ('pack_32_2x16_split', 0, 'b@16')),
     ('pack_32_2x16_split', a, b)),
    (('ior', ('iand(is_used_once)', 'a@32', '#c(agx_is_u16)'),
      ('pack_32_2x16_split', 0, 'b@16')),
     ('pack_32_2x16_split',
      ('iand', ('unpack_32_2x16_split_x', a), ('u2u16', c)), b)),
]

# |a - b| of two unsigned bytes: their 16-bit differences a - b and b - a are
# opt_selects hoists single-use negations out of select trees so the final
# negation can fold into a downstream add, but it runs after
# nir_opt_algebraic_late, which is what forms isub. Fold it here: a separate
# ineg costs a zero and a subtract on AGX3, the isub is one instruction.
fold_ineg_add = [
    (('iadd', a, ('ineg', b)), ('isub', a, b)),
]

# |a - b| and 2^16 - |a - b| > 255 (or both 0), so the smaller one is the
# magnitude. Two independent 16-bit subtracts and an unsigned minimum replace
# the widened subtract, its negation and the signed maximum.
def u8_absdiff():
    left, right = ('u2u16', 'a@8'), ('u2u16', 'b@8')
    absdiff = ('u2u32', ('umin@16', ('isub@16', left, right),
                         ('isub@16', right, left)))
    rules = []
    for delta in (('isub@32(is_used_once)', ('u2u32', 'a@8'), ('u2u32', 'b@8')),
                  ('iadd@32(is_used_once)', ('u2u32', 'a@8'),
                   ('ineg', ('u2u32', 'b@8')))):
        rules += [(('iabs', delta), absdiff)]
    for delta in (('isub@32', ('u2u32', 'a@8'), ('u2u32', 'b@8')),
                  ('iadd@32', ('u2u32', 'a@8'), ('ineg', ('u2u32', 'b@8')))):
        rules += [(('imax@32(agx_u8_absdiff_uses_match)', delta, ('ineg', delta)),
                   absdiff),
                  (('imax@32(agx_u8_absdiff_uses_match)', ('ineg', delta), delta),
                   absdiff)]
    return rules

# M5 converts an unsigned byte or half in a half register to f32 directly. A
# zero-extended value converts exactly as signed or unsigned, so the widening
# copy is not needed.
# Canonicalize constant offsets across integer subtractions so unrolled
# diagonal address expressions like (a + c1) - (b + c2) CSE onto (a - b) + (c1 - c2).
reassoc_const_offsets = [
    (('ineg@32', ('iadd@32(is_used_once)', 'a(is_not_const)', '#c')),
     ('iadd', ('ineg', a), ('ineg', c))),
    (('iadd@32', ('iadd@32', 'a(is_not_const)', '#c'), ('ineg', ('iadd@32', 'b(is_not_const)', '#d'))),
     ('iadd', ('isub', a, b), ('isub', c, d))),
    (('iadd@32', 'a(is_not_const)', ('ineg', ('iadd@32', 'b(is_not_const)', '#d'))),
     ('iadd', ('isub', a, b), ('ineg', d))),
    (('iadd@32', ('iadd@32', 'a(is_not_const)', '#c'), ('ineg', 'b(is_not_const)')),
     ('iadd', ('isub', a, b), c)),
    (('iadd@32', ('iadd@32(is_used_once)', 'a(is_not_const)', '#c'), ('iadd@32(is_used_once)', 'b(is_not_const)', '#d')),
     ('iadd', ('iadd', a, b), ('iadd', c, d))),
    (('iadd@32', ('iadd@32(is_used_once)', 'a(is_not_const)', '#c'), 'b(is_not_const)'),
     ('iadd', ('iadd', a, b), c)),
    (('isub@32', ('iadd@32', 'a(is_not_const)', '#c'), ('iadd@32', 'b(is_not_const)', '#d')),
     ('iadd', ('isub', a, b), ('isub', c, d))),
    (('isub@32', 'a(is_not_const)', ('iadd@32', 'b(is_not_const)', '#c')),
     ('iadd', ('isub', a, b), ('ineg', c))),
    (('isub@32', ('iadd@32', 'a(is_not_const)', '#c'), 'b(is_not_const)'),
     ('iadd', ('isub', a, b), c)),
]

# Drop aligned addends under low-bit masks ((a + b) & (2^k - 1) == b & (2^k - 1)
# when (a & (2^k - 1)) == 0) and merge sums of disjoint masks of the same value
# ((x & m1) + (x & m2) == x & (m1 | m2)). Collapses redundant byte-in-word
# shared/buffer address splits before imad fusion.
fold_aligned_masks = [
    (('iand', ('iadd', 'a@32(agx_is_multiple_of_2)', 'b@32'), 1), ('iand', 'b', 1)),
    (('iand', ('iadd', 'a@32(agx_is_multiple_of_4)', 'b@32'), 3), ('iand', 'b', 3)),
    (('iand', ('iadd', 'a@32(agx_is_multiple_of_8)', 'b@32'), 7), ('iand', 'b', 7)),
    (('iand', ('iadd', 'a@32(agx_is_multiple_of_16)', 'b@32'), 15), ('iand', 'b', 15)),
    (('iand', ('iadd', 'a@32(agx_is_multiple_of_32)', 'b@32'), 31), ('iand', 'b', 31)),
    (('iand', ('iadd', 'a@32(agx_is_multiple_of_64)', 'b@32'), 63), ('iand', 'b', 63)),
    (('iand', ('iadd', 'a@32(agx_is_multiple_of_128)', 'b@32'), 127), ('iand', 'b', 127)),
    (('iand', ('iadd', 'a@32(agx_is_multiple_of_256)', 'b@32'), 255), ('iand', 'b', 255)),
    (('ishl', ('ushr', 'a@32(agx_is_multiple_of_4)', 2), 1), ('ushr', 'a', 1)),
    (('amul', ('ushr', 'a@32(agx_is_multiple_of_4)', 2), 2), ('ushr', 'a', 1)),
    (('imul', ('ushr', 'a@32(agx_is_multiple_of_4)', 2), 2), ('ushr', 'a', 1)),
    (('iand', ('ushr', 'a@32(agx_is_multiple_of_4)', 1), 0xfffffffe), ('ushr', 'a', 1)),
    (('ishl', ('ushr', 'a@32(agx_is_multiple_of_2)', 1), 1), 'a'),
    (('amul', ('ushr', 'a@32(agx_is_multiple_of_2)', 1), 2), 'a'),
    (('imul', ('ushr', 'a@32(agx_is_multiple_of_2)', 1), 2), 'a'),
    (('ishl', ('ushr', 'a@32(agx_is_multiple_of_4)', 2), 2), 'a'),
    (('amul', ('ushr', 'a@32(agx_is_multiple_of_4)', 2), 4), 'a'),
    (('imul', ('ushr', 'a@32(agx_is_multiple_of_4)', 2), 4), 'a'),
    (('iand', 'a@32(agx_is_multiple_of_2)', 0xfffffffe), 'a'),
    (('iand', 'a@32(agx_is_multiple_of_4)', 0xfffffffc), 'a'),
    (('iand', 'a@32(agx_is_multiple_of_8)', 0xfffffff8), 'a'),
    (('ishl@32(agx_is_aligned_ubfe_shl32)',
      ('ubitfield_extract@32', 'a@32', '#off', '#bits'), '#s'),
     ('ubitfield_extract', 'a', ('isub', 'off', ('iand', 's', 31)),
      ('iadd', 'bits', ('iand', 's', 31)))),
    (('iand@32(agx_is_no_carry_iadd_iand32)', ('iadd@32', 'a@32', '#c'), '#m'),
     ('iand', 'a', 'm')),
    (('iand', ('iand', 'x@32', '#c'), '#d'), ('iand', 'x', ('iand', c, d))),
    (('iand', 'x@32', 0xffffffff), 'x'),
    (('iadd(agx_iadd_disjoint_masks)', ('iand', 'x@32', '#c'), ('iand', 'x@32', '#d')),
     ('iand', 'x', ('ior', c, d))),
    (('iadd(agx_iadd_disjoint_masks_nested)', ('iand', 'x@32', '#c'),
      ('iadd', 'a@32', ('iand', 'x@32', '#d'))),
     ('iadd', 'a', ('iand', 'x', ('ior', c, d)))),
    # Distribute an outer constant shift across a single-use constant-offset
    # ior/iadd of a shifted index: ((a << m) op c) << k == (a << (m+k)) op (c << k)
    # when 1 <= m, k and m + k < 32. Lets CSE share one combined shift and lets
    # address lowering and bounds sharing fold (c << k) into load/check immediates.
    (('ishl@32(agx_is_nested_const_shift32)',
      ('ior(is_used_once)', ('ishl@32', 'a@32', '#m'), '#c'), '#k'),
     ('ior', ('ishl', 'a', ('iadd', ('iand', 'm', 31), ('iand', 'k', 31))),
      ('ishl', 'c', ('iand', 'k', 31)))),
    (('ishl@32(agx_is_nested_const_shift32)',
      ('iadd(is_used_once)', ('ishl@32', 'a@32', '#m'), '#c'), '#k'),
     ('iadd', ('ishl', 'a', ('iadd', ('iand', 'm', 31), ('iand', 'k', 31))),
      ('ishl', 'c', ('iand', 'k', 31)))),
    # Cancel (a * c) + ((b +/- a * d) << s) == b << s when c +/- (d << s) == 0
    # mod 2^32, common in 2D cooperative tile stores tile[i / W][i % W].
    (('iadd@32(agx_is_cancelling_mul_add32)',
      ('imul@32', 'a@32', '#c'),
      ('ishl@32', ('iadd@32', 'b@32', ('imul@32', 'a@32', '#d')), '#s')),
     ('ishl', 'b', 's')),
    (('iadd@32(agx_is_cancelling_mul_add32)',
      ('imul@32', 'a@32', '#c'),
      ('ishl@32', ('isub@32', 'b@32', ('imul@32', 'a@32', '#d')), '#s')),
     ('ishl', 'b', 's')),
    (('iadd@32(agx_is_cancelling_mul_add32)',
      ('imul@32', 'a@32', '#c'),
      ('iadd@32', 'b@32', ('imul@32', 'a@32', '#d'))),
     'b'),
    (('iadd@32(agx_is_cancelling_mul_add32)',
      ('imul@32', 'a@32', '#c'),
      ('isub@32', 'b@32', ('imul@32', 'a@32', '#d'))),
     'b'),
]

# nir_opt_algebraic folds u2u32(u2u8(a@32)) to extract_u8(a, 0) only when
# !options->lower_extract_byte. Aurora sets lower_extract_byte = true, so
# unsigned 8-bit downcast-upcast round-trips survive into AGX IR as dead
# 16-bit masks and zero-extends unless folded to explicit masks here. Also
# collapse 8->16->ushr->32 widening chains while preserving 16-bit shift-count
# modulo-16 semantics.
fold_u8_roundtrip = [
    (('u2u32', ('u2u8', 'a@32')), ('iand', a, 0xff)),
    (('u2u32', ('u2u8', 'a@16')), ('u2u32', ('iand', a, 0xff))),
    (('iand', ('ushr', ('u2u16', 'a@8'), 'b@32'), 0xff),
     ('ushr', ('u2u16', a), b)),
    (('iand', ('u2u32', ('iand', 'a@16', '#c')), '#d'),
     ('iand', ('u2u32', a), ('iand', ('u2u32', c), d))),
    (('u2u32', ('ushr', ('u2u16', 'a@8'), 'b@32')),
     ('ushr', ('u2u32', a), ('iand', b, 15))),
]

# Packed 2x3-bit signed dequantization:
#   q_lo in [0, 3], q_hi_inv = ((hb & 1) ^ 1) << 2 in {0, 4}
#   float(q_lo) - float(q_hi_inv) == float(q_lo | ((hb & 1) << 2)) - 4.0f
# Bit-exact (including signed zero) for all 3-bit signed values in [-4, 3].
# Merging both fields into one 16-bit byte pair lets AGX3C/G18G unpack both
# lanes with a single normflt (U8NORM) and fold the -4.0 bias into a shared
# scale FMA.
_hi_inv_3bit = ('ishl', ('ixor', ('iand', 'b@32', 0x101), 0x101), 2)
_packed16_3bit = ('u2u16', ('ior', ('iand', a, 0x303),
                                   ('ishl', ('iand', b, 0x101), 2)))

fold_packed_3bit_signed = [
    (('fadd', ('u2f32', ('u2u8', ('iand', 'a@32', 0x303))),
              ('fneg', ('u2f32', ('u2u8', _hi_inv_3bit)))),
     ('fadd', ('u2f32', ('u2u8', _packed16_3bit)), -4.0)),
    (('fadd', ('u2f32', ('u2u8', ('ushr', ('iand', 'a@32', 0x303), 8))),
              ('fneg', ('u2f32', ('u2u8', ('ushr', _hi_inv_3bit, 8))))),
     ('fadd', ('u2f32', ('ushr', _packed16_3bit, 8)), -4.0)),
]

m5_narrow_to_float = [
    (('i2f32', ('u2u32', 'a@8')), ('u2f32', a)),
    (('u2f32', ('u2u32', 'a@8')), ('u2f32', a)),
    (('i2f32', ('u2u32', 'a@16')), ('u2f32', a)),
    (('u2f32', ('u2u32', 'a@16')), ('u2f32', a)),
    (('u2f32', ('iand', ('u2u32', 'a@16'), '#c(agx_is_non_byte_mask16)')),
     ('u2f32', ('iand@16', 'a', ('u2u16', 'c')))),
    (('i2f32', ('iand', ('u2u32', 'a@16'), '#c(agx_is_non_byte_mask16)')),
     ('u2f32', ('iand@16', 'a', ('u2u16', 'c')))),
    (('u2f32', ('ushr', ('u2u32', 'a@16'), '#k(agx_is_shift_1_to_15)')),
     ('u2f32', ('ushr@16', 'a', 'k'))),
    (('i2f32', ('ushr', ('u2u32', 'a@16'), '#k(agx_is_shift_1_to_15)')),
     ('u2f32', ('ushr@16', 'a', 'k'))),
    (('u2f32', ('ubitfield_extract(agx_is_top_bits_ubfe16)', ('u2u32', 'a@16'), '#o', '#b')),
     ('u2f32', ('ushr@16', 'a', 'o'))),
    (('i2f32', ('ubitfield_extract(agx_is_top_bits_ubfe16)', ('u2u32', 'a@16'), '#o', '#b')),
     ('u2f32', ('ushr@16', 'a', 'o'))),
]

# A hand-written flush of a denormal operand to a zero of the same sign, as
# Kyty's GCN translation emits before transcendentals. G17P's fp32 arithmetic,
# transcendentals and comparisons flush denormal operands themselves (measured:
# rcp, rsqrt, sqrt, log2, exp2, fmul, fadd, ffma and flt of 2^-127 behave as of
# +0, with or without a flush-to-zero execution mode), so the flush is redundant
# when only such instructions read it.
drop_operand_flushes = [
    (('bcsel(agx_only_read_by_flushing_alu)',
      ('ult', ('iand', 'a@32', 0x7fffffff), 0x800000),
      ('iand', a, 0x80000000), a), a),
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-p', '--import-path', required=True)
    args = parser.parse_args()
    sys.path.insert(0, args.import_path)
    run()

def run():
    import nir_algebraic  # pylint: disable=import-error

    print('#include "agx_nir.h"')
    print('#include "agx_nir_aligned_bounds.h"')
    print('#include "agx_nir_algebraic_helpers.h"')
    print('#include "nir.h"')
    print('#include "nir_search.h"')
    print("""
static bool
agx_is_fusable_cmp(UNUSED const nir_search_state *state,
                   const nir_alu_instr *instr, unsigned src,
                   UNUSED unsigned num_components,
                   UNUSED const uint8_t *swizzle)
{
   nir_alu_instr *src_alu = nir_src_as_alu(instr->src[src].src);
   if (!src_alu || src_alu->def.num_components != 1)
      return false;
   switch (src_alu->op) {
   case nir_op_ilt:
   case nir_op_ige:
   case nir_op_ult:
   case nir_op_uge:
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_flt:
   case nir_op_fge:
   case nir_op_feq:
   case nir_op_fneu:
      return true;
   default:
      return false;
   }
}

static bool
agx_is_not_fusable_cmp(UNUSED const nir_search_state *state,
                       const nir_alu_instr *instr, unsigned src,
                       unsigned num_components, const uint8_t *swizzle)
{
   return !agx_is_fusable_cmp(state, instr, src, num_components, swizzle);
}

static bool
agx_is_unsigned_select_impl(nir_scalar s, unsigned depth)
{
   if (nir_scalar_is_const(s)) {
      /* NIR folds what does not fit differently than the hardware converts */
      const double value = nir_scalar_as_float(s);
      return value >= 0 && value <= 4294967040.0;
   }

   return depth && nir_scalar_is_alu(s) &&
          nir_scalar_alu_op(s) == nir_op_bcsel &&
          list_is_singular(&s.def->uses) &&
          agx_is_unsigned_select_impl(nir_scalar_chase_alu_src(s, 1),
                                      depth - 1) &&
          agx_is_unsigned_select_impl(nir_scalar_chase_alu_src(s, 2),
                                      depth - 1);
}

/* A constant that converts to a 32-bit unsigned integer, or a tree of selects
 * among them that nothing else reads.
 */
static bool
agx_is_unsigned_select(UNUSED const nir_search_state *state,
                       const nir_alu_instr *instr, unsigned src,
                       unsigned num_components, const uint8_t *swizzle)
{
   return num_components == 1 &&
          agx_is_unsigned_select_impl(
             nir_get_scalar(instr->src[src].src.ssa, swizzle[0]), 4);
}

static bool
agx_selected_f2i32_controls_match(const nir_alu_instr *instr)
{
   if (instr->op != nir_op_bcsel || instr->def.bit_size != 32 ||
       instr->def.num_components != 1)
      return false;
   nir_instr *left_instr = nir_def_instr(instr->src[1].src.ssa);
   nir_instr *right_instr = nir_def_instr(instr->src[2].src.ssa);
   if (left_instr->type != nir_instr_type_alu ||
       right_instr->type != nir_instr_type_alu)
      return false;
   const nir_alu_instr *left = nir_instr_as_alu(left_instr);
   const nir_alu_instr *right = nir_instr_as_alu(right_instr);
   return left->op == nir_op_f2i32 && right->op == nir_op_f2i32 &&
          left->def.num_components == 1 && right->def.num_components == 1 &&
          left->fp_math_ctrl == right->fp_math_ctrl;
}
""")

    print("""
/* imax(d, -d) where d has no other use than this maximum and its negation. */
/* True when every use of a 1-bit boolean op is the condition of a bcsel whose
 * true or false arm is a single-use bcsel sharing one of this op's predicates,
 * so collapsing all uses kills the boolean op with zero live-value increase. */
static bool
agx_bcsel_cond_collapses(const nir_alu_instr *instr)
{
   if (instr->def.bit_size != 1 || instr->def.num_components != 1)
      return false;
   if (list_is_singular(&instr->def.uses))
      return true;
   nir_def *op0 = instr->src[0].src.ssa;
   nir_def *op1 = NULL;
   if (instr->op == nir_op_ior || instr->op == nir_op_iand) {
      op1 = instr->src[1].src.ssa;
   } else if (instr->op == nir_op_bcsel) {
      if (nir_src_is_const(instr->src[1].src))
         op1 = instr->src[2].src.ssa;
      else if (nir_src_is_const(instr->src[2].src))
         op1 = instr->src[1].src.ssa;
      else
         return false;
   } else {
      return false;
   }
   nir_foreach_use_including_if(src, &instr->def) {
      if (nir_src_is_if(src))
         return false;
      nir_instr *use = nir_src_use_instr(src);
      if (use->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *ualu = nir_instr_as_alu(use);
      if (ualu->op != nir_op_bcsel || src != &ualu->src[0].src)
         return false;
      bool matched = false;
      for (unsigned arm = 1; arm <= 2; arm++) {
         nir_alu_instr *arm_alu = nir_src_as_alu(ualu->src[arm].src);
         if (arm_alu && arm_alu->op == nir_op_bcsel &&
             list_is_singular(&arm_alu->def.uses) &&
             (arm_alu->src[0].src.ssa == op0 ||
              arm_alu->src[0].src.ssa == op1)) {
            matched = true;
            break;
         }
      }
      if (!matched)
         return false;
   }
   return true;
}

static bool
agx_u8_absdiff_uses_match(const nir_alu_instr *instr)
{
   const nir_alu_instr *x = nir_src_as_alu(instr->src[0].src);
   const nir_alu_instr *y = nir_src_as_alu(instr->src[1].src);
   if (!x || !y)
      return false;
   const nir_alu_instr *neg = x->op == nir_op_ineg ? x : y;
   const nir_alu_instr *delta = x->op == nir_op_ineg ? y : x;
   return neg->op == nir_op_ineg && neg != delta &&
          neg->src[0].src.ssa == &delta->def &&
          neg->instr.block == instr->instr.block &&
          delta->instr.block == instr->instr.block &&
          list_is_singular(&neg->def.uses) &&
          list_length(&delta->def.uses) == 2;
}

/* Whether every read of the value is by an fp32 instruction measured to flush
 * a denormal operand on G17P, possibly through selects. */
static bool
agx_only_read_by_flushing_alu_impl(const nir_alu_instr *instr, unsigned depth)
{
   if (depth > 4)
      return false;

   nir_foreach_use_including_if(src, &instr->def) {
      if (nir_src_is_if(src))
         return false;
      nir_instr *user = nir_src_use_instr(src);
      if (user->type != nir_instr_type_alu)
         return false;
      const nir_alu_instr *alu = nir_instr_as_alu(user);
      unsigned index = (nir_alu_src *)container_of(src, nir_alu_src, src) -
                       alu->src;
      switch (alu->op) {
      case nir_op_bcsel:
         if (index == 0 || !agx_only_read_by_flushing_alu_impl(alu, depth + 1))
            return false;
         break;
      case nir_op_frcp:
      case nir_op_frsq:
      case nir_op_fsqrt:
      case nir_op_flog2:
      case nir_op_fexp2:
      case nir_op_fmul:
      case nir_op_fadd:
      case nir_op_ffma:
      case nir_op_flt:
      case nir_op_fge:
      case nir_op_feq:
      case nir_op_fneu:
         if (alu->def.bit_size != 32 && alu->op != nir_op_flt &&
             alu->op != nir_op_fge && alu->op != nir_op_feq &&
             alu->op != nir_op_fneu)
            return false;
         break;
      default:
         return false;
      }
   }
   return true;
}

static bool
agx_only_read_by_flushing_alu(const nir_alu_instr *instr)
{
   return agx_only_read_by_flushing_alu_impl(instr, 0);
}

static bool
agx_is_u24_bounded(UNUSED const nir_search_state *state,
                   const nir_alu_instr *instr, unsigned src,
                   unsigned num_components, const uint8_t *swizzle)
{
   for (unsigned i = 0; i < num_components; ++i) {
      nir_scalar s = nir_scalar_chase_movs(
         nir_scalar_resolved(instr->src[src].src.ssa, swizzle[i]));
      if (nir_scalar_is_const(s)) {
         if (nir_scalar_as_uint(s) > 0xffffffu)
            return false;
         continue;
      }
      if (!nir_scalar_is_alu(s))
         return false;
      switch (nir_scalar_alu_op(s)) {
      case nir_op_u2u32: {
         nir_scalar inner = nir_scalar_chase_alu_src(s, 0);
         if (inner.def->bit_size > 16)
            return false;
         break;
      }
      case nir_op_iand: {
         nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
         nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
         bool ok =
            (nir_scalar_is_const(s0) && nir_scalar_as_uint(s0) <= 0xffffffu) ||
            (nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) <= 0xffffffu);
         if (!ok)
            return false;
         break;
      }
      case nir_op_ushr: {
         nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
         if (!nir_scalar_is_const(sh) || (nir_scalar_as_uint(sh) & 31u) < 8u)
            return false;
         break;
      }
      case nir_op_ubitfield_extract: {
         nir_scalar bits = nir_scalar_chase_alu_src(s, 2);
         if (!nir_scalar_is_const(bits) || nir_scalar_as_uint(bits) > 24u)
            return false;
         break;
      }
      default:
         return false;
      }
   }
   return true;
}

static bool
agx_alu_is_const_shl_s(const nir_alu_instr *alu, unsigned *out_s)
{
   if (alu->def.num_components != 1 || alu->def.bit_size != 32)
      return false;

   if (alu->op == nir_op_ishl && nir_src_is_const(alu->src[1].src)) {
      unsigned s = nir_alu_src_as_uint(alu->src[1]) & 31u;
      if (s >= 1 && s <= 4) {
         *out_s = s;
         return true;
      }
   } else if (alu->op == nir_op_imadshl_agx &&
              nir_src_is_const(alu->src[0].src) &&
              nir_alu_src_as_uint(alu->src[0]) == 0 &&
              nir_src_is_const(alu->src[1].src) &&
              nir_alu_src_as_uint(alu->src[1]) == 1 &&
              nir_src_is_const(alu->src[3].src)) {
      unsigned s = nir_alu_src_as_uint(alu->src[3]);
      if (s >= 1 && s <= 4) {
         *out_s = s;
         return true;
      }
   }
   return false;
}

static void
agx_def_shift_add_stats(nir_def *def, const nir_block *blk, unsigned s,
                        unsigned *out_count, bool *out_existing)
{
   unsigned count = 0;
   bool existing = false;
   const nir_block *def_blk = nir_def_instr(def)->block;

   nir_foreach_use(u, def) {
      nir_instr *ui = nir_src_use_instr(u);
      if (ui->type != nir_instr_type_alu)
         continue;
      const nir_alu_instr *alu = nir_instr_as_alu(ui);
      unsigned us = 0;
      if (agx_alu_is_const_shl_s(alu, &us) && us == s) {
         if (ui->block == blk || ui->block == def_blk) {
            nir_def *shifted =
               alu->op == nir_op_ishl ? alu->src[0].src.ssa : alu->src[2].src.ssa;
            if (shifted == def)
               existing = true;
         }
         continue;
      }
      if (ui->block == blk && alu->op == nir_op_iadd &&
          alu->def.num_components == 1 && alu->def.bit_size == 32 &&
          list_is_singular(&alu->def.uses)) {
         nir_src *use_src = list_first_entry(&alu->def.uses, nir_src, use_link);
         if (!nir_src_is_if(use_src)) {
            nir_instr *sh_i = nir_src_use_instr(use_src);
            if (sh_i->type == nir_instr_type_alu &&
                agx_alu_is_const_shl_s(nir_instr_as_alu(sh_i), &us) && us == s)
               count++;
         }
      }
   }

   *out_count = count;
   *out_existing = existing;
}

static bool
agx_is_shared_shift_base(UNUSED const nir_search_state *state,
                         const nir_alu_instr *instr, unsigned src,
                         unsigned num_components, UNUSED const uint8_t *swizzle)
{
   if (instr->op != nir_op_iadd || num_components != 1 ||
       instr->def.num_components != 1 || instr->def.bit_size != 32 ||
       nir_src_is_const(instr->src[src].src))
      return false;

   nir_def *a = instr->src[src].src.ssa;
   nir_def *b = instr->src[1 - src].src.ssa;
   if (a == b || a->num_components != 1 || a->bit_size != 32 ||
       b->bit_size != 32 || nir_src_is_const(instr->src[1 - src].src))
      return false;

   if (!list_is_singular(&instr->def.uses))
      return false;
   nir_src *use_src = list_first_entry(&instr->def.uses, nir_src, use_link);
   if (nir_src_is_if(use_src))
      return false;
   nir_instr *sh_i = nir_src_use_instr(use_src);
   if (sh_i->type != nir_instr_type_alu)
      return false;
   unsigned s = 0;
   if (!agx_alu_is_const_shl_s(nir_instr_as_alu(sh_i), &s))
      return false;

   unsigned a_cnt = 0, b_cnt = 0;
   bool a_exist = false, b_exist = false;
   agx_def_shift_add_stats(a, instr->instr.block, s, &a_cnt, &a_exist);
   if (b->num_components == 1)
      agx_def_shift_add_stats(b, instr->instr.block, s, &b_cnt, &b_exist);

   if (a_exist && !b_exist)
      return true;
   if (b_exist && !a_exist)
      return false;
   if (a_exist && b_exist)
      return src == 0;
   if (a_cnt < 2)
      return false;
   if (a_cnt > b_cnt)
      return true;
   if (a_cnt < b_cnt)
      return false;
   return src == 0;
}

static bool
agx_alu_is_imadshl_add_s(const nir_alu_instr *alu, unsigned *out_s)
{
   if (alu->op != nir_op_imadshl_agx || alu->def.num_components != 1 ||
       alu->def.bit_size != 32 || !nir_src_is_const(alu->src[1].src) ||
       nir_alu_src_as_uint(alu->src[1]) != 1 ||
       !nir_src_is_const(alu->src[3].src))
      return false;
   unsigned s = nir_alu_src_as_uint(alu->src[3]);
   if (s < 1 || s > 4)
      return false;
   *out_s = s;
   return true;
}

static void
agx_def_imadshl_stride_stats(nir_def *def, uint8_t comp, const nir_block *blk,
                             unsigned s, unsigned *out_count,
                             bool *out_existing)
{
   unsigned count = 0;
   bool existing = false;
   const nir_block *def_blk = nir_def_instr(def)->block;

   nir_foreach_use(u, def) {
      nir_instr *ui = nir_src_use_instr(u);
      if (ui->type != nir_instr_type_alu)
         continue;
      const nir_alu_instr *alu = nir_instr_as_alu(ui);
      unsigned us = 0;
      if (agx_alu_is_const_shl_s(alu, &us) && us == s) {
         if (ui->block == blk || ui->block == def_blk) {
            const nir_alu_src *sh_src =
               alu->op == nir_op_ishl ? &alu->src[0] : &alu->src[2];
            if (sh_src->src.ssa == def && sh_src->swizzle[0] == comp)
               existing = true;
         }
         continue;
      }
      if (ui->block == blk && alu->op == nir_op_imul &&
          alu->def.num_components == 1 && alu->def.bit_size == 32 &&
          list_is_singular(&alu->def.uses)) {
         const nir_alu_src *asrc = container_of(u, nir_alu_src, src);
         if (asrc->swizzle[0] != comp)
            continue;
         nir_src *use_src = list_first_entry(&alu->def.uses, nir_src, use_link);
         if (!nir_src_is_if(use_src)) {
            nir_instr *oi = nir_src_use_instr(use_src);
            if (oi->type == nir_instr_type_alu && oi->block == blk) {
               const nir_alu_instr *oalu = nir_instr_as_alu(oi);
               if (agx_alu_is_imadshl_add_s(oalu, &us) && us == s &&
                   use_src == &oalu->src[2].src)
                  count++;
            }
         }
      }
   }

   *out_count = count;
   *out_existing = existing;
}

static bool
agx_is_shared_imadshl_stride(UNUSED const nir_search_state *state,
                             const nir_alu_instr *instr, unsigned src,
                             unsigned num_components, const uint8_t *swizzle)
{
   if (instr->op != nir_op_imul || num_components != 1 ||
       instr->def.num_components != 1 || instr->def.bit_size != 32 ||
       !list_is_singular(&instr->def.uses))
      return false;

   nir_src *use_src = list_first_entry(&instr->def.uses, nir_src, use_link);
   if (nir_src_is_if(use_src))
      return false;
   nir_instr *oi = nir_src_use_instr(use_src);
   if (oi->type != nir_instr_type_alu)
      return false;
   const nir_alu_instr *outer = nir_instr_as_alu(oi);
   unsigned s = 0;
   if (!agx_alu_is_imadshl_add_s(outer, &s) || use_src != &outer->src[2].src)
      return false;

   if (nir_src_is_const(instr->src[src].src)) {
      uint32_t c = (uint32_t)nir_src_comp_as_uint(instr->src[src].src, swizzle[0]);
      uint32_t shifted = c << s;
      return c != 0 && shifted <= 255u && (shifted >> s) == c;
   }
   if (nir_src_is_const(instr->src[1 - src].src))
      return false;

   nir_def *a = instr->src[src].src.ssa;
   uint8_t a_comp = swizzle[0];
   nir_def *b = instr->src[1 - src].src.ssa;
   uint8_t b_comp = instr->src[1 - src].swizzle[0];
   if (a->bit_size != 32 || b->bit_size != 32 || (a == b && a_comp == b_comp))
      return false;

   unsigned a_cnt = 0, b_cnt = 0;
   bool a_exist = false, b_exist = false;
   agx_def_imadshl_stride_stats(a, a_comp, outer->instr.block, s, &a_cnt,
                                &a_exist);
   agx_def_imadshl_stride_stats(b, b_comp, outer->instr.block, s, &b_cnt,
                                &b_exist);

   if (a_exist && !b_exist)
      return true;
   if (b_exist && !a_exist)
      return false;
   if (a_exist && b_exist)
      return src == 0;
   if (a_cnt < 2)
      return false;
   if (a_cnt > b_cnt)
      return true;
   if (a_cnt < b_cnt)
      return false;
   if (!a->divergent && b->divergent)
      return true;
   if (a->divergent && !b->divergent)
      return false;
   return src == 0;
}

static bool
agx_is_finite_float_const(UNUSED const nir_search_state *state,
                          const nir_alu_instr *instr, unsigned src,
                          unsigned num_components, const uint8_t *swizzle)
{
   if (!nir_src_is_const(instr->src[src].src))
      return false;

   for (unsigned i = 0; i < num_components; ++i) {
      double v = nir_src_comp_as_float(instr->src[src].src, swizzle[i]);
      if (!isfinite(v))
         return false;
   }
   return true;
}
""")

    print(nir_algebraic.AlgebraicPass("agx_nir_cleanup_amul", cleanup_amul).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_drop_operand_flushes",
                                      drop_operand_flushes).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_fuse_lea", fuse_lea).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_lower_lea", lower_lea).render())

    print(nir_algebraic.AlgebraicPass("agx_nir_lower_algebraic_late",
                                      lower_sm5_shift + lower_pack +
                                      lower_selects).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_cleanup_pack",
                                      cleanup_pack).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_lower_f2f16_rtz",
                                      lower_f2f16_rtz).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_lower_f2bf_rtne",
                                      lower_f2bf_rtne).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_lower_bf2f",
                                      lower_bf2f).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_lower_bf_alu",
                                      lower_bf_alu).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_avoid_square_overflow",
                                      avoid_square_overflow).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_fuse_selects",
                                      opt_selects).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_fold_pixel_coord",
                                      fold_pixel_coord).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_fold_pixel_center",
                                      fold_pixel_center).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_fold_ineg_add",
                                      fold_ineg_add).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_fold_extract16_bfe",
                                      fold_extract16_bfe).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_fuse_doubled_add",
                                      fuse_doubled_add).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_fold_byte_to_float",
                                      fold_byte_to_float).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_fold_ubyte_to_float",
                                      fold_ubyte_to_float).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_fold_u8_roundtrip",
                                      fold_u8_roundtrip).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_fold_packed_3bit_signed",
                                      fold_packed_3bit_signed).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_fold_u2f_cmp",
                                      fold_u2f_cmp).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_fold_d3d_float_to_int",
                                      fold_d3d_float_to_int).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_opt_u8_absdiff",
                                      u8_absdiff()).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_opt_m5_narrow_to_float",
                                      m5_narrow_to_float).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_reassoc_const_offsets",
                                      reassoc_const_offsets).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_fold_aligned_masks",
                                      fold_aligned_masks).render())
    # nir_opt_idiv_const lowers signed idiv(a, 2^k) to
    # imul(imin(imax(a, -1), 1), ushr(iabs(a), k)), which takes 9 AGX ops.
    # Fold to the exact 3- or 4-op sign-bias shift (bit-exact for all int32_t,
    # including INT32_MIN).
    fold_signed_pow2_idiv = []
    for k in range(1, 31):
        bias = ('ushr', 'a', 31) if k == 1 else ('ushr', ('ishr', 'a', 31), 32 - k)
        repl = ('ishr', ('iadd', 'a', bias), k)
        for sign in (('imin', ('imax', 'a@32', -1), 1),
                     ('imax', ('imin', 'a@32', 1), -1)):
            fold_signed_pow2_idiv += [
                (('imul@32', sign, ('ushr', ('iabs', 'a@32'), k)), repl),
            ]

    # Constant reassociation can distribute only the left shift of a
    # rotate over an add. Reuse the unshifted sum when the two constants
    # agree modulo 2^32. Both counts must be in range for EXTR.
    rotate_add = [
        (('ior', ('ushr(is_used_once)', ('iadd', 'a@32', '#bias(uint)'), '#r(uint)'),
                 ('iadd(is_used_once)', ('ishl', a, '#l(uint)'), '#offset(uint)')),
         ('extr_agx', ('iadd', a, 'bias'), ('iadd', a, 'bias'), 'r', 0),
         nir_algebraic.TransformCondExpr(
             'r > 0 && r < 32 && l == 32 - r && (uint32_t)(bias << l) == offset')),
    ]

    # A right shift whose vacated high bits are filled from a constant is a
    # funnel shift with that constant as the high word. The common case is
    # (x >> 9) | 0x3f800000, which turns random bits into a float in [1, 2).
    # A constant bit that overlaps the shifted value needs the OR.
    fuse_extr_const = []
    for shifted, count in [
        (('ushr(is_used_once)', 'a@32', '#s(uint)'), 's'),
        (('extract_u16(is_used_once)', 'a@32', 1), 16),
        (('extract_u8(is_used_once)', 'a@32', 3), 24),
    ]:
        fuse_extr_const += [
            (('ior', shifted, '#k(uint)'),
             ('extr_agx', a, ('ushr', 'k', ('isub', 32, count)), count, 0),
             nir_algebraic.TransformCondExpr(
                 f'{count} > 0 && {count} < 32 && '
                 f'(k & BITFIELD64_MASK(32 - {count})) == 0')),
        ]

    print(nir_algebraic.AlgebraicPass("agx_nir_fold_u16_layer", fold_u16_layer).render())
    print(nir_algebraic.AlgebraicPass("agx_nir_fuse_algebraic_late",
                                      fuse_extr + rotate_add +
                                      fuse_extr_const + fuse_ubfe +
                                      fuse_imad + ixor_bcsel +
                                      fold_aligned_bounds + fold_byte_swap +
                                      fold_selected_f2i32 +
                                      fuse_sign_select +
                                      opt_flrp_contract +
                                      opt_isfinite +
                                      opt_ffma_offset_cancel +
                                      fold_signed_pow2_idiv).render())


# Comparing u2f32(a) against u2f32(b) or i2f32(b) when b is provably an
# unsigned integer <= 2^24 - 1 (0xffffff) is bit-for-bit identical to comparing
# the underlying 32-bit unsigned integers directly, eliminating int-to-float
# conversions before agx_nir_lower_bitfield_u2f() expands u2f32(bitfield).
fold_u2f_cmp = [
    (('fge', ('u2f32', 'a@32'), ('u2f32', 'b@32(agx_is_u24_bounded)')),
     ('uge', a, b)),
    (('flt', ('u2f32', 'a@32'), ('u2f32', 'b@32(agx_is_u24_bounded)')),
     ('ult', a, b)),
    (('fge', ('u2f32', 'a@32(agx_is_u24_bounded)'), ('u2f32', 'b@32')),
     ('uge', a, b)),
    (('flt', ('u2f32', 'a@32(agx_is_u24_bounded)'), ('u2f32', 'b@32')),
     ('ult', a, b)),
    (('feq', ('u2f32', 'a@32'), ('u2f32', 'b@32(agx_is_u24_bounded)')),
     ('ieq', a, b)),
    (('fneu', ('u2f32', 'a@32'), ('u2f32', 'b@32(agx_is_u24_bounded)')),
     ('ine', a, b)),
    (('fge', ('u2f32', 'a@32'), ('i2f32', 'b@32(agx_is_u24_bounded)')),
     ('uge', a, b)),
    (('flt', ('u2f32', 'a@32'), ('i2f32', 'b@32(agx_is_u24_bounded)')),
     ('ult', a, b)),
    (('fge', ('i2f32', 'a@32(agx_is_u24_bounded)'), ('u2f32', 'b@32')),
     ('uge', a, b)),
    (('flt', ('i2f32', 'a@32(agx_is_u24_bounded)'), ('u2f32', 'b@32')),
     ('ult', a, b)),
    (('feq', ('u2f32', 'a@32'), ('i2f32', 'b@32(agx_is_u24_bounded)')),
     ('ieq', a, b)),
    (('fneu', ('u2f32', 'a@32'), ('i2f32', 'b@32(agx_is_u24_bounded)')),
     ('ine', a, b)),
]

if __name__ == '__main__':
    main()
