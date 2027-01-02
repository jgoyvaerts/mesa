# Copyright 2018 Rob Clark
# Copyright 2019 Collabora, Ltd.
# SPDX-License-Identifier: MIT

libasahi_agx_files = files(
  'agx_compile.c',
  'agx_nir_lower_cmat.c',
  'agx_nir_lower_cmat_sw.c',
  'agx_nir_opt_cmat_magic_bias.c',
  'agx_nir_lower_dot_4x8.c',
  'agx_nir_lower_float8.c',
  'agx_nir_lower_float8_agx3d.c',
  'agx_nir_match_gemm.c',
  'agx_dce.c',
  'agx_liveness.c',
  'agx_insert_waits.c',
  'agx_nir_lower_address.c',
  'agx_nir_lower_denorm_preserve.c',
  'agx_nir_lower_fma_rte.c',
  'agx_nir_contract_invariant.c',
  'agx_nir_lower_bitfield_u2f.c',
  'agx_nir_scalarize_int64.c',
  'agx_nir_lower_divmod64.c',
  'agx_nir_lower_atomics.c',
  'agx_nir_opt_divergent_atomics.c',
  'agx_nir_opt_early_vertex_outputs.c',
  'agx_nir_lower_shared_atomic64.c',
  'agx_nir_lower_global_atomic64.c',
  'agx_nir_opt_factor_const_mul.c',
  'agx_nir_opt_factor_offset_minmax.c',
  'agx_nir_opt_factor_switch.c',
  'agx_nir_opt_run_length_threshold.c',
  'agx_nir_opt_hoist_fanin_alu.c',
  'agx_nir_opt_hoist_if_loads.c',
  'agx_nir_opt_cse_guarded_ifs.c',
  'agx_nir_opt_readonly_array_copies.c',
  'agx_nir_opt_promote_loop_temp_deref.c',
  'agx_nir_opt_nonneg_idiv.c',
  'agx_nir_opt_half_bitfield_extract.c',
  'agx_nir_opt_flatten_loads.c',
  'agx_nir_opt_subgroup_reduce.c',
  'agx_nir_opt_shared_index_sort.c',
  'agx_nir_opt_shared_vec2.c',
  'agx_nir_opt_workgroup_tex_tile.c',
  'agx_nir_unroll_and_jam.c',
  'agx_nir_unroll_runtime_loops.c',
  'agx_nir_narrow_barriers.c',
  'agx_nir_opt_uniform_stride.c',
  'agx_nir_merge_global_words.c',
  'agx_nir_opt_shifted_index.c',
  'agx_nir_fold_agx3c_offsets.c',
  'agx_nir_opt_popcount_idiom.c',
  'agx_nir_opt_clamped_words.c',
  'agx_nir_opt_top2_min.c',
  'agx_nir_opt_factor_loop_mac.c',
  'agx_nir_opt_uniform_affine_bcsel.c',
  'agx_nir_opt_affine_iv_sr.c',
  'agx_shader_profile.c',
  'agx_nir_opt_uniform_matmul.c',
  'agx_nir_opt_matrix_chain.c',
  'agx_nir_opt_loop_accumulators.c',
  'agx_nir_opt_unobserved_phis.c',
  'agx_nir_opt_lane_webs.c',
  'agx_nir_opt_guard_alu.c',
  'agx_nir_opt_merge_loop_exits.c',
  'agx_nir_opt_merge_nested_early_exits.c',
  'agx_nir_opt_tail_merge_if.c',
  'agx_nir_opt_narrow_subword_loads.c',
  'agx_nir_opt_guard_chains.c',
  'agx_nir_opt_workgroup_origin.c',
  'agx_nir_opt_workgroup_z_invariant_tex.c',
  'agx_nir_opt_pack_byte_lut_select.c',
  'agx_nir_opt_const_lut_select.c',
  'agx_nir_opt_select_load.c',
  'agx_nir_pair_record_loads.c',
  'agx_nir_opt_selected_gradient.c',
  'agx_nir_fold_coord_mode.c',
  'agx_nir_unswitch_wrapped_coords.c',
  'agx_nir_unswitch_uniform_mode.c',
  'agx_nir_fuse_sum_addend.c',
  'agx_nir_share_linear_sums.c',
  'agx_nir_opt_shared_reductions.c',
  'agx_nir_opt_factor_sums.c',
  'agx_nir_opt_factor_blends.c',
  'agx_nir_opt_affine_fp.c',
  'agx_nir_opt_trig_identities.c',
  'agx_nir_opt_finite_checks.c',
  'agx_nir_opt_conditional_sums.c',
  'agx_nir_pipeline_link_reads.c',
  'agx_nir_opt_guard_selected_loads.c',
  'agx_nir_opt_guard_mix.c',
  'agx_nir_opt_guard_zero_blend.c',
  'agx_nir_opt_guard_zero_product.c',
  'agx_nir_opt_u8x4_hsum.c',
  'agx_nir_opt_licm.c',
  'agx_nir_opt_remat_past_loops.c',
  'agx_nir_opt_pack_disjoint_phis.c',
  'agx_nir_opt_phi_loads.c',
  'agx_nir_opt_dw_conv_3x3.c',
  'agx_nir_opt_uniform_idiv.c',
  'agx_nir_opt_monotonic_bit_insert.c',
  'agx_nir_opt_iv_divmod.c',
  'agx_nir_opt_const_loop_unroll.c',
  'agx_nir_opt_unswitch_affine_bounds.c',
  'agx_nir_opt_sink_branch_alu.c',
  'agx_nir_opt_sink_frag_sample_uses.c',
  'agx_nir_opt_sink_loop_sample_uses.c',
  'agx_nir_opt_pair_cond_tex.c',
  'agx_nir_opt_batch_raymarch_tex.c',
  'agx_nir_opt_batch_guarded_txf.c',
  'agx_nir_opt_16bit_tex.c',
  'agx_nir_opt_sink_conditional_loads.c',
  'agx_nir_opt_sink_load_diamonds.c',
  'agx_nir_opt_uniform_stride_chains.c',
  'agx_nir_lower_position_inf.c',
  'agx_nir_lower_clip_m1_1.c',
  'agx_nir_lower_viewport_remap.c',
  'agx_nir_lower_cull_distance.c',
  'agx_nir_lower_fminmax.c',
  'agx_nir_lower_agx3d_ftz.c',
  'agx_nir_lower_fp16_rtz.c',
  'agx_nir_lower_fp16_ftz.c',
  'agx_nir_lower_fp32_rtz.c',
  'agx_nir_lower_word_bounds.c',
  'agx_nir_opt_coarse_dynamic_bounds.c',
  'agx_nir_opt_divergent_record_bounds.c',
  'agx_nir_opt_coarse_ubo_bounds.c',
  'agx_nir_opt_ubo_granule_zero_page.c',
  'agx_nir_opt_ubo_zero_page.c',
  'agx_nir_share_bounds.c',
  'agx_nir_lower_frag_sidefx.c',
  'agx_nir_lower_sample_mask.c',
  'agx_nir_opt_hoist_demotes.c',
  'agx_nir_rematerialize_handles.c',
  'agx_nir_lower_discard_zs_emit.c',
  'agx_nir_lower_interpolation.c',
  'agx_nir_lower_agx3b_combined_sampler.c',
  'agx_nir_ray_query.c',
  'agx_nir_gen1_ray_query.c',
  'agx_nir_rq_loops.c',
  'agx_nir_lower_math.c',
  'agx_nir_lower_shared_bitsize.c',
  'agx_nir_opt_shared_phase_cse.c',
  'agx_nir_opt_shared_pingpong.c',
  'agx_nir_opt_wave_id_prologue.c',
  'agx_nir_workgroup_eval.c',
  'agx_nir_lower_subgroups.c',
  'agx_nir_lower_compute_derivatives.c',
  'agx_nir_lower_workgroup_split.c',
  'agx_nir_opt_txf_bounds.c',
  'agx_nir_lower_texture.c',
  'agx_nir_agx3c_mesh.c',
  'agx_nir_gen1_mesh.c',
  'agx3_mesh_core.c',
  'agx_nir_opt_preamble.c',
  'agx_nir_unflatten_wide_selects.c',
  'agx_nir_opt_bcsel_guard.c',
  'agx_nir_opt_packed_sbfe.c',
  'agx_nir_clamp_unorm16_unit_z.c',
  'agx_nir_opt_log_sqrt.c',
  'agx_nir_opt_sink_varyings.c',
  'agx_nir_opt_sqrt_threshold_guards.c',
  'agx_nir_opt_narrow_widening_phis.c',
  'agx_lower_64bit.c',
  'agx_lower_divergent_shuffle.c',
  'agx_lower_parallel_copy.c',
  'agx_lower_pseudo.c',
  'agx_lower_spill.c',
  'agx_lower_uniform_sources.c',
  'agx_pack.c',
  'agx3_pack.c',
  'agx3_lower_uniform_program.c',
  'agx3_lower_cprog_inputs.c',
  'agx3_cprog_input.c',
  'agx3_select_core.c',
  'agx3_copy_core.c',
  'agx3_isel_core.c',
  'agx3_iadd_core.c',
  'agx3_pack_binary.c',
  'agx3_transcode.c',
  'agx3_reencode_cache.c',
  'agx3_binder.c',
  'agx3_atomic_core.c',
  'agx3_cf_core.c',
  'agx3_mem_core.c',
  'agx3_local_tps_core.c',
  'agx3_scs_core.c',
  'agx3c_rt_core.c',
  'agx3_subgroup_core.c',
  'agx3_matrix_core.c',
  'agx3_static_spill_core.c',
  'agx3_ioto_load_packer.c',
  'agx3_ioto_load_packer.h',
  'agx3_ioto_uniform_program.c',
  'agx3_ioto_uniform_program.h',
  'agx3_compute_program.c',
  'agx3_compute_program.h',
  'agx3_graphics_program.c',
  'agx3c_graphics_program.c',
  'agx3_graphics_program.h',
  'agx3_tex_core.c',
  'agx3_falu_mod_core.c',
  'agx3_uniform_alu.c',
  'agx3_uniform_integer.c',
  'agx3_vary_core.c',
  'agx3_tile_core.c',
  'agx3_pixel_core.c',
  'agx3_stage_core.c',
  'agx3_fltnorm_core.c',
  'agx3_writeout_core.c',
  'agx3_zs_core.c',
  'agx3_rt_core.c',
  'agx3_rt_gen1_entry.c',
  'agx3_rt_gen1_default.c',
  'agx3_rt_gen1_triangle.c',
  'agx3_rt_gen1_aabb.c',
  'agx3_rt_gen1_instance_push.c',
  'agx3_rt_gen1_runtime_constants.c',
  'agx3_rt_gen1_clique.c',
  'agx3_rt_gen1_runtime_tables.c',
  'agx3_rt_gen1_traversal.c',
  'agx3_slot_core.c',
  'agx3_resource_ir.c',
  'agx3_lower_texture_publications.c',
  'agx3_fixed_dependencies.c',
  'agx3_alu_core.c',
  'agx3_funop_core.c',
  'agx3_sr_core.c',
  'agx_performance.c',
  'agx_print.c',
  'agx_pressure_schedule.c',
  'agx_ir.c',
  'agx_opt_cse.c',
  'agx_opt_licm.c',
  'agx_opt_break_if.c',
  'agx_opt_empty_else.c',
  'agx_opt_jmp_none.c',
  'agx_opt_normflt_dot_scale.c',
  'agx_opt_compact_constants.c',
  'agx_opt_promote_constants.c',
  'agx_opt_register_cache.c',
  'agx_optimizer.c',
  'agx_repair_ssa.c',
  'agx_reindex_ssa.c',
  'agx_spill.c',
  'agx_register_allocate.c',
  'agx_validate.c',
  'agx_validate_ra.c',
)

agx_nir_algebraic_c = custom_target(
  input : 'agx_nir_algebraic.py',
  output : 'agx_nir_algebraic.c',
  command : [
    prog_python, '@INPUT@', '-p', dir_compiler_nir,
  ],
  capture : true,
  depend_files : nir_algebraic_depends,
)

agx_opcodes_h = custom_target(
  input : ['agx_opcodes.h.py'],
  output : 'agx_opcodes.h',
  command : [prog_python, '@INPUT@'],
  capture : true,
  depend_files : files('agx_opcodes.py'),
)

idep_agx_opcodes_h = declare_dependency(
  sources : [agx_opcodes_h],
  include_directories : include_directories('.'),
)

agx_opcodes_c = custom_target(
  input : ['agx_opcodes.c.py'],
  output : 'agx_opcodes.c',
  command : [prog_python, '@INPUT@'],
  capture : true,
  depend_files : files('agx_opcodes.py'),
)

agx_builder_h = custom_target(
  input : ['agx_builder.h.py'],
  output : 'agx_builder.h',
  command : [prog_python, '@INPUT@'],
  capture : true,
  depend_files : files('agx_opcodes.py'),
)

idep_agx_builder_h = declare_dependency(
  sources : [agx_builder_h],
  include_directories : include_directories('.'),
)

# The AGX3 encoding tables, generated from their descriptions.
agx3_tables_c = []
foreach t : ['agx3b', 'agx3c', 'agx3d']
  agx3_tables_c += custom_target(
    input : ['agx3_compose/gen_agx3_tables.py',
             'agx3_compose/@0@_tables.txt'.format(t)],
    output : '@0@_tables.c'.format(t),
    command : [prog_python, '@INPUT0@', '@INPUT1@', '-o', '@OUTPUT@'],
    depend_files : files('agx3_compose/agx3_table.py'),
  )
endforeach

# The AGX3 encoder, its inverse and the three encoding tables, built once for
# the compiler, the drivers and every test. A static link takes only the
# tables it references.
libagx3_compose = static_library(
  'agx3_compose',
  files(
    'agx3_compose/agx3_compose.c',
    'agx3_compose/agx3_decode.c',
  ),
  agx3_tables_c,
  include_directories : include_directories('agx3_compose'),
  c_args : [no_override_init_args],
  gnu_symbol_visibility : 'hidden',
  build_by_default : false,
)

libasahi_compiler = static_library(
  'asahi_compiler',
  [libasahi_agx_files, agx_opcodes_c, agx_nir_algebraic_c],
  dependencies: [idep_nir, idep_agx_pack, idep_agx_opcodes_h, idep_agx_builder_h,
                 idep_mesautil, idep_libagx],
  link_with : [libagx3_compose, libagx2_disasm, libagx3b_disasm, libagx3c_disasm,
               libagx3d_disasm],
  c_args : [no_override_init_args, '-Wno-c2x-extensions',
            '-DAGX3_HAVE_AGX3D_TABLE'],
  gnu_symbol_visibility : 'hidden',
  build_by_default : false,
)

if with_tests
  # NIR builder macros expand to {0, __VA_ARGS__}, which triggers Clang's
  # -Wc99-designator on every C++ call passing designated arguments.
  agx_test_cpp_args = [
    cpp_msvc_compat_args,
    cpp.get_supported_arguments('-Wno-c99-designator'),
  ]

  test(
    'agx_nir_opt_dw_conv_3x3',
    executable(
      'agx_nir_opt_dw_conv_3x3_test',
      files('test/test-dw-conv-3x3.c'),
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
      include_directories : [inc_include, inc_src],
    ),
    suite : ['asahi'],
  )
  test(
    'agx_nir_opt_bcsel_guard',
    executable(
      'agx_nir_opt_bcsel_guard_test',
      files('test/test-opt-bcsel-guard.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )
  # The generated tables hold exactly the rows of the tables their
  # descriptions were made from.
  foreach t : ['agx3b', 'agx3c', 'agx3d']
    test(
      '@0@_tables'.format(t),
      prog_python,
      args : [files('agx3_compose/gen_agx3_tables.py'), '--verify',
              files('agx3_compose/@0@_tables.txt'.format(t))],
      suite : ['asahi'],
    )
  endforeach

  # The generator refuses the rows the encoder applies without a test.
  test(
    'agx3_tables_refusals',
    prog_python,
    args : [files('test/test-gen-agx3-refusals.py'),
            files('agx3_compose/gen_agx3_tables.py')],
    suite : ['asahi'],
  )

  # agx3_bind_compose()'s memo against the table walk, on every instruction
  # of the native witness texts.
  test(
    'agx3_bind_memo',
    executable(
      'agx3_bind_memo_test',
      files(
        'agx3_binder.c',
        'test/test-agx3-bind-memo.c',
      ),
      c_args : [c_msvc_compat_args, no_override_init_args,
                '-DAGX3_HAVE_AGX3D_TABLE'],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
      link_with : [libagx3_compose, libagx3c_disasm, libagx3d_disasm],
    ),
    suite : ['asahi'],
    args : [meson.project_source_root() / 'src/aurora/compiler/test/native/g18g'],
  )

  test(
    'agx3_subgroup_core',
    executable(
      'agx3_subgroup_core_test',
      files(
        'agx3_subgroup_core.c',
        'agx3_binder.c',
        'test/test-agx3-subgroup-core.c',
      ),
      link_with : [libagx3_compose],
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_tex_core',
    executable(
      'agx3_tex_core_test',
      files('test/test-agx3-tex-core.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
      dependencies : [idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_transcode',
    executable(
      'agx3_transcode_test',
      files('test/test-agx3-transcode.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
      dependencies : [idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_falu_mod_core',
    executable(
      'agx3_falu_mod_core_test',
      files(
        'agx3_falu_mod_core.c',
        'agx3_binder.c',
        'test/test-agx3-falu-mod-core.c',
      ),
      link_with : [libagx3_compose],
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_vary_core',
    executable(
      'agx3_vary_core_test',
      files(
        'agx3_vary_core.c',
        'agx3_binder.c',
        'test/test-agx3-vary-core.c',
      ),
      link_with : [libagx3_compose],
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_cf_core',
    executable(
      'agx3_cf_core_test',
      files(
        'agx3_cf_core.c',
        'agx3_binder.c',
        'test/test-agx3-cf-core.c',
      ),
      link_with : [libagx3_compose],
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_tile_core',
    executable(
      'agx3_tile_core_test',
      files(
        'agx3_tile_core.c',
        'agx3_sr_core.c',
        'agx3_binder.c',
        'test/test-agx3-tile-core.c',
      ),
      link_with : [libagx3_compose],
      c_args : [c_msvc_compat_args, no_override_init_args, '-UNDEBUG',
                '-DAGX3_HAVE_AGX3D_TABLE'],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_atomic_core',
    executable(
      'agx3_atomic_core_test',
      files(
        'agx3_atomic_core.c',
        'agx3_binder.c',
        'test/test-agx3-atomic-core.c',
      ),
      link_with : [libagx3_compose],
      c_args : [c_msvc_compat_args, no_override_init_args, '-UNDEBUG',
                '-DAGX3_HAVE_AGX3D_TABLE'],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_mem_core',
    executable(
      'agx3_mem_core_test',
      files(
        'agx3_mem_core.c',
        'agx3_binder.c',
        'test/test-agx3-mem-core.c',
      ),
      link_with : [libagx3_compose],
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_alu_core',
    executable(
      'agx3_alu_core_test',
      files(
        'agx3_alu_core.c',
        'agx3_falu_mod_core.c',
        'agx3_binder.c',
        'agx3_pack.c',
        'test/test-agx3-alu-core.c',
      ),
      link_with : [libagx3_compose],
      c_args : [c_msvc_compat_args, no_override_init_args, '-UNDEBUG'],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3c_fsel_uniform',
    executable(
      'agx3c_fsel_uniform_test',
      files(
        'agx3_alu_core.c',
        'agx3_falu_mod_core.c',
        'agx3_binder.c',
        'agx3_pack.c',
        'test/test-agx3c-fsel-uniform.c',
      ),
      link_with : [libagx3_compose],
      c_args : [c_msvc_compat_args, no_override_init_args, '-UNDEBUG'],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_g17p_producers',
    executable(
      'agx3_g17p_producers_test',
      files('test/test-agx3b-producers.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
      dependencies : [idep_nir, idep_agx_opcodes_h, idep_agx_builder_h,
                      idep_mesautil, idep_libagx],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  # The encoder's selection in every exclusive choice group against the first
  # alternative, in table order, whose predicates hold.
  test(
    'agx3_group_select',
    executable(
      'agx3_group_select_test',
      files(
        'test/test-agx3-group-select.c',
      ),
      link_with : [libagx3_compose],
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_compose_corpus',
    executable(
      'agx3_compose_corpus_test',
      files(
        'test/test-agx3-compose-corpus.c',
      ),
      link_with : [libagx3_compose],
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_slot_core',
    executable(
      'agx3_slot_core_test',
      files(
        'agx3_slot_core.c',
        'test/test-agx3-slot-core.c',
      ),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_resource_ir',
    executable(
      'agx3_resource_ir_test',
      files(
        'agx3_resource_ir.c',
        'test/test-agx3-resource-ir.c',
      ),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_iadd_core',
    executable(
      'agx3_iadd_core_test',
      files(
        'agx3_iadd_core.c',
        'agx3_binder.c',
        'test/test-agx3-iadd-core.c',
      ),
      link_with : [libagx3_compose],
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_isel_core',
    executable(
      'agx3_isel_core_test',
      files(
        'agx3_isel_core.c',
        'agx3_binder.c',
        'test/test-agx3-isel-core.c',
      ),
      link_with : [libagx3_compose],
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_copy_core',
    executable(
      'agx3_copy_core_test',
      files(
        'agx3_copy_core.c',
        'agx3_binder.c',
        'test/test-agx3-copy-core.c',
      ),
      link_with : [libagx3_compose],
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_ioto_load_packer',
    executable(
      'agx3_ioto_load_packer_test',
      files(
        'agx3_ioto_load_packer.c',
        'agx3_cprog_input.c',
        'agx3_static_spill_core.c',
        'agx3_mem_core.c',
        'agx3_binder.c',
        '../lib/agx_ioto_core.c',
        '../lib/agx_ioto_load_core.c',
        'test/test-agx3-ioto-load-packer.c',
      ),
      link_with : [libagx3_compose],
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_ioto_uniform_program',
    executable(
      'agx3_ioto_uniform_program_test',
      files(
        'agx3_copy_core.c',
        'agx3_ioto_uniform_program.c',
        'agx3_ioto_load_packer.c',
        'agx3_cprog_input.c',
        'agx3_static_spill_core.c',
        'agx3_mem_core.c',
        'agx3_binder.c',
        '../lib/agx_ioto_core.c',
        '../lib/agx_ioto_load_core.c',
        '../lib/agx_ioto_profile_core.c',
        '../lib/agx_ioto_state_core.c',
        '../lib/agx_ioto_preshader_core.c',
        '../lib/agx_ioto_program_core.c',
        'test/test-agx3-ioto-uniform-program.c',
      ),
      link_with : [libagx3_compose],
      c_args : [c_msvc_compat_args, no_override_init_args],
      dependencies : [idep_mesautil],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
    ),
    suite : ['asahi'],
  )

  agx3_compile_fail_closed_test = executable(
    'agx3_compile_fail_closed_test',
    files('test/test-agx3-compile-fail-closed.c'),
    c_args : [c_msvc_compat_args, no_override_init_args],
    gnu_symbol_visibility : 'hidden',
    dependencies : [idep_nir, idep_mesautil],
    link_with : [libasahi_compiler],
  )
  test(
    'agx3_compile_fail_closed',
    agx3_compile_fail_closed_test,
    suite : ['asahi'],
  )
  test(
    'g18g_half_icmpsel',
    agx3_compile_fail_closed_test,
    args : ['--g18g-half-icmpsel-only'],
    env : ['AGX_MESA_DEBUG=shaders'],
    suite : ['asahi'],
  )

  test(
    'agx3_cmat_mixed_mma8',
    executable(
      'agx3_cmat_mixed_mma8_test',
      files('test/test-agx3-cmat-mixed-mma8.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3b_cmat16',
    executable(
      'agx3b_cmat16_test',
      files('test/test-agx3b-cmat16.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )
  test(
    'agx3_matrix_core',
    executable(
      'agx3_matrix_core_test',
      files('test/test-agx3-matrix-core.cpp'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      cpp_args : [cpp_msvc_compat_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_wide_imad',
    executable(
      'agx3_wide_imad_test',
      files('test/test-agx3-wide-imad.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_agx_opcodes_h, idep_agx_builder_h, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3b_encoding_opts',
    executable(
      'agx3b_encoding_opts_test',
      files('test/test-agx3b-encoding-opts.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_int64',
    executable(
      'agx3_int64_test',
      files('test/test-agx3-int64.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx_byte_to_float',
    executable(
      'agx_byte_to_float_test',
      files('test/test-agx-byte-to-float.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx_mesh_spill',
    executable(
      'agx_mesh_spill_test',
      files('test/test-agx-mesh-spill.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_g17p_device_barrier',
    executable(
      'agx3_g17p_device_barrier_test',
      files('test/test-agx3b-device-barrier.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_pixel_core',
    executable(
      'agx3_pixel_core_test',
      files(
        'agx3_pixel_core.c',
        'agx3_binder.c',
        'test/test-agx3-pixel-core.c',
      ),
      link_with : [libagx3_compose],
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_funop_core',
    executable(
      'agx3_funop_core_test',
      files(
        'agx3_funop_core.c',
        'agx3_binder.c',
        'test/test-agx3-funop-core.c',
      ),
      link_with : [libagx3_compose],
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_graphics_compile',
    executable(
      'agx3_graphics_compile_test',
      files('test/test-agx3-graphics-compile.c'),
      libagx[1],
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil, idep_libpoly],
      link_with : [libasahi_compiler, libpoly_nir],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_graphics_program',
    executable(
      'agx3_graphics_program_test',
      files(
        'agx3_graphics_program.c',
        'agx3c_graphics_program.c',
        'agx3_copy_core.c',
        'agx3_ioto_uniform_program.c',
        'agx3_ioto_load_packer.c',
        'agx3_cprog_input.c',
        'agx3_static_spill_core.c',
        'agx3_mem_core.c',
        'agx3_binder.c',
        '../lib/agx_ioto_core.c',
        '../lib/agx_ioto_load_core.c',
        '../lib/agx_ioto_profile_core.c',
        '../lib/agx_ioto_state_core.c',
        '../lib/agx_ioto_preshader_core.c',
        '../lib/agx_ioto_program_core.c',
        'test/test-agx3-graphics-program.c',
      ),
      link_with : [libagx3_compose],
      c_args : [c_msvc_compat_args, no_override_init_args],
      dependencies : [idep_mesautil],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
    ),
    suite : ['asahi'],
  )
  test(
    'agx_tests',
    executable(
      'agx_tests',
      files(
         'test/test-compact-constants.cpp',
         'test/test-agx3-pair-mov-imm16.cpp',
         'test/test-agx3-pack-binary.cpp',
         'test/test-agx3d-local-imm12.cpp',
         'test/test-agx3-pack-sharing.cpp',
         'test/test-lower-math.cpp',
         'test/test-opt-trig-affine.cpp',
         'test/test-agx3c-first-pass-legalize.cpp',
         'test/test-minifloat.cpp',
         'test/test-optimizer.cpp',
         'test/test-pressure-cse.cpp',
         'test/test-remat-high-pressure-chains.cpp',
         'test/test-ilp-cprog-cap.cpp',
         'test/test-agx3b-compute-occupancy-schedule.cpp',
         'test/test-rte-fma.cpp',
         'test/test-image-atomic-metadata.cpp',
         'test/test-ballot-count.cpp',
         'test/test-shuffle-uniform-index.cpp',
         'test/test-subgroup-uniform-ids.cpp',
         'test/test-agx3-ballot-modifiers.cpp',
         'test/test-border-index.cpp',
         'test/test-aligned-bounds.cpp',
         'test/test-agx2-ballot-modifiers.cpp',
         'test/test-agx2-bitfield-width.cpp',
         'test/test-agx2-image-acquire.cpp',
         'test/test-agx2-cmat.cpp',
         'test/test-cmat-magic-bias.cpp',
         'test/test-agx2-level-zero.cpp',
         'test/test-float8.cpp',
         'test/test-agx3d-float8.cpp',
         'test/test-agx2-texel-buffer.cpp',
         'test/test-agx3-shared-fence.cpp',
         'test/test-lower-shared-atomic64.cpp',
         'test/test-lower-global-atomic64.cpp',
         'test/test-opt-jmp-none.cpp',
         'test/test-normflt-dot-scale.cpp',
         'test/test-sink-frag-sample-uses.cpp',
         'test/test-byte-swap.cpp',
         'test/test-fuse-sign-select.cpp',
         'test/test-bitfield-u2f.cpp',
         'test/test-minmax-canonical.cpp',
         'test/test-workgroup-split.cpp',
         'test/test-selected-f2i.cpp',
         'test/test-flrp-contract.cpp',
         'test/test-contract-invariant.cpp',
         'test/test-isfinite-ffma-cancel.cpp',
         'test/test-uniform-matmul.cpp',
         'test/test-matrix-chain.cpp',
         'test/test-monotonic-bit-insert.cpp',
         'test/test-agx3-feature-matching-opts.cpp',
         'test/test-agx3-byte-lut-extract.cpp',
         'test/test-agx-const-lut-select.cpp',
         'test/test-agx3-find-lsb.cpp',
         'test/test-iv-divmod.cpp',
         'test/test-agx3-fm-wave2.cpp',
         'test/test-buffer-format-groups.cpp',
         'test/test-txf-bbox-versioning.cpp',
         'test/test-scalarize-int64.cpp',
         'test/test-lower-divmod64.cpp',
         'test/test-gen1-rq-overlap.cpp',
         'test/test-spill-fallback.cpp',
         'test/test-spill-repeat-pair.cpp',
         'test/test-spill-far-clean-evict.cpp',
         'test/test-spill-accum-chains.cpp',
         'test/test-spill-repeat-varying.cpp',
         'test/test-agx3-spill-split-occupancy.cpp',
         'test/test-coarse-dynamic-bounds.cpp',
         'test/test-opt-divergent-record-bounds.cpp',
         'test/test-coarse-ubo-bounds.cpp',
         'test/test-ubo-zero-page-and-postdom-hoist.cpp',
         'test/test-spill-edge-scratch.cpp',
         'test/test-spill-phi-sources.cpp',
         'test/test-spill-loop-phi-fanout.cpp',
         'test/test-unflatten-wide-selects.cpp',
         'test/test-agx-register-cache.cpp',
         'test/test-agx3c-collect-split.cpp',
         'test/test-dce-device-load.cpp',
         'test/test-opt-licm.cpp',
         'test/test-licm-cutset.cpp',
         'test/test-remat-past-loops.cpp',
         'test/test-vtx-loop-const-split.cpp',
         'test/test-ra-split-phi.cpp',
         'test/test-ra-split-pack.cpp',
         'test/test-liveness.cpp',
         'test/test-agx3b-mod3-ra.cpp',
         'test/test-nir-integer-licm.cpp',
         'test/test-opt-pack-disjoint-phis.cpp',
         'test/test-opt-phi-loads.cpp',
         'test/test-uniform-affine-bcsel.cpp',
         'test/test-affine-iv-sr.cpp',
         'test/test-nir-loop-accumulators.cpp',
         'test/test-merge-loop-exits.cpp',
         'test/test-unobserved-phis.cpp',
         'test/test-lane-webs.cpp',
         'test/test-guard-alu.cpp',
         'test/test-guard-mix.cpp',
         'test/test-guard-zero-blend.cpp',
         'test/test-guard-zero-product.cpp',
         'test/test-ra-early-kill.cpp',
         'test/test-ra-uniform-phi.cpp',
         'test/test-register-stats.cpp',
         'test/test-rt-register-pressure.cpp',
         'test/test-sampled-compute-register-cap.cpp',
         'test/test-trial-pack-gate.cpp',
         'test/test-tier1-trial-budget.cpp',
         'test/test-early-vertex-outputs.cpp',
         'test/test-uniform-remat.cpp',
         'test/test-lower-pseudo.cpp',
         'test/test-lower-parallel-copy.cpp',
         'test/test-clone-pre-ilp.cpp',
         'test/test-schedule-reuse.cpp',
         'test/test-lower-spill.cpp',
         'test/test-repair-ssa.cpp',
         'test/test-validate.cpp',
         'test/test-preamble-image-payload.cpp',
         'test/test-preamble-share-values.cpp',
         'test/test-preamble-speculative-buffer.cpp',
         'test/test-preamble-modifiers.cpp',
         'test/test-preamble-texture-policy.cpp',
        'test/test-preamble-bases.cpp',
         'test/test-cprog-cleanup.cpp',
         'test/test-agx3c-packed-lod.cpp',
         'test/test-agx3b-level-word.cpp',
         'test/test-preamble-half-exports.cpp',
         'test/test-preamble-half-loop-operands.cpp',
         'test/test-demote-early-kill.cpp',
         'test/test-hoist-demotes.cpp',
         'test/test-preamble-half-word-exports.cpp',
         'test/test-preamble-hoist.cpp',
         'test/test-quad-control.cpp',
         'test/test-preamble-priority.cpp',
         'test/test-sink-load-diamonds.cpp',
         'test/test-signed-zero-fma.cpp',
         'test/test-negated-minifloat.cpp',
         'test/test-dual-absolute-select.cpp',
         'test/test-cleanup-pack.cpp',
         'test/test-finite-checks.cpp',
         'test/test-native-form-regressions.cpp',
         'test/test-inline-mrt.cpp',
         'test/test-mrt-terminal-tail.cpp',
         'test/test-agx3-cprog-spill-certificate.cpp',
         'test/test-agx3-sr.cpp',
         'test/test-agx3-scs.cpp',
         'test/test-agx3-register-copy.cpp',
         'test/test-agx3-uniform-alu.cpp',
         'test/test-position-order.cpp',
         'test/test-position-inf.cpp',
         'test/test-clip-m1-1.cpp',
         'test/test-viewport-remap.cpp',
         'test/test-mixed-uniform-alu.cpp',
         'test/test-agx3-integer-fusion.cpp',
         'test/test-agx3-integer-lowering.cpp',
         'test/test-agx3b-uniform-shifts.cpp',
         'test/test-agx3-unary-lowering.cpp',
         'test/test-agx3-pixel-hoist.cpp',
         'test/test-agx3-pixel-lock-shrink.cpp',
         'test/test-agx3-interlock-epilog-pixwait.cpp',
         'test/test-agx3-fsel-uniform.cpp',
         'test/test-agx3-uniform-comparands.cpp',
         'test/test-agx3-cube-scratch.cpp',
         'test/test-internal-scratch.cpp',
         'test/test-bg-shader-schedule.cpp',
         'test/test-fminmax-constant-denorm.cpp',
         'test/test-denorm-preserve-fma.cpp',
         'test/test-agx3d-icmpsel-uniform-ftz.cpp',
         'test/test-fp16-rtz.cpp',
         'test/test-fp16-ftz.cpp',
         'test/test-fp32-rtz.cpp',
         'test/test-fminmax-signed-zero.cpp',
         'test/test-drop-operand-flushes.cpp',
         'test/test-shared-byte-offsets.cpp',
         'test/test-agx3c-fp32-pipe.cpp',
         'test/test-agx3c-subgroup-reduce.cpp',
         'test/test-agx3c-runtime-loops.cpp',
         'test/test-agx3-vision-opts.cpp',
         'test/test-shared-reductions.cpp',
         'test/test-device-load-batches.cpp',
         'test/test-fuse-lea-constants.cpp',
         'test/test-agx3c-branch-sink.cpp',
         'test/test-divergence-load-agx.cpp',
         'test/test-nir-pair-record-loads.cpp',
         'test/test-shader-profile.cpp',
         'test/test-store-read-back.cpp',
         'test/test-lower-address-exact-scale.cpp',
         'test/test-lower-address-checked-offsets.cpp',
         'test/test-ftz-subgroup-minmax.cpp',
         'test/test-lower-atomics.cpp',
         'test/test-bfdot.cpp',
         'test/test-mixed-fdot.cpp',
         'test/test-agx3c-half-widen-once.cpp',
         'test/test-shrink-memory-loads.cpp',
         'test/test-agx3c-byte-to-float.cpp',
         'test/test-agx3b-byte-unpack.cpp',
         'test/test-agx3-half-integer.cpp',
         'test/test-fold-narrowed-half.cpp',
         'test/test-fold-u8-roundtrip.cpp',
         'test/test-fold-pixel-coord.cpp',
         'test/test-frag-shading-rate.cpp',
         'test/test-agx3c-float-minmax-reduce.cpp',
         'test/test-lower-address-wide-shift.cpp',
         'test/test-lower-address-two-offsets.cpp',
         'test/test-lower-address-split-carry.cpp',
         'test/test-select-shifted-half.cpp',
         'test/test-lane-function-shuffle.cpp',
         'test/test-agx3c-copy-schedule.cpp',
         'test/test-agx3c-frag-sample-schedule.cpp',
         'test/test-agx3b-frag-dense-sample-schedule.cpp',
         'test/test-agx-tile-read-schedule.cpp',
         'test/test-preamble-flag-branches.cpp',
         'test/test-factor-const-mul.cpp',
         'test/test-factor-offset-minmax.cpp',
         'test/test-run-length-threshold.cpp',
         'test/test-factor-blends.cpp',
         'test/test-factor-sums.cpp',
         'test/test-agx3-compute-hoist-mlp.cpp',
         'test/test-promote-loop-temp-deref.cpp',
         'test/test-packed-sbfe.cpp',
         'test/test-nonneg-idiv.cpp',
         'test/test-narrow-barriers.cpp',
         'test/test-popcount-idiom.cpp',
         'test/test-clamped-words.cpp',
         'test/test-half-bitfield-extract.cpp',
         'test/test-flatten-loads.cpp',
         'test/test-narrow-subword-loads.cpp',
         'test/test-shared-phase-cse.cpp',
         'test/test-shared-pingpong.cpp',
         'test/test-wave-id-prologue.cpp',
         'test/test-u8x4-hsum.cpp',
         'test/test-guard-chains.cpp',
      'test/test-workgroup-origin.cpp',
      'test/test-workgroup-z-invariant-tex.cpp',
      'test/test-workgroup-tex-tile.cpp',
         'test/test-hoist-loads.cpp',
      'test/test-insert-waits.cpp',
         'test/test-opt-log-sqrt-sink-varyings.cpp',
         'test/test-ra-mov-modifiers.cpp',
         # agx_chip_isa_encoding() (test-native-form-regressions.cpp) lives
         # in libasahi_lib, which this test does not link.
         '../lib/agx_chip.c',
      ),
      c_args : [c_msvc_compat_args, no_override_init_args],
      cpp_args : agx_test_cpp_args,
      gnu_symbol_visibility : 'hidden',
      dependencies: [idep_gtest, idep_nir, idep_agx_opcodes_h, idep_agx_builder_h,
                     idep_agx_pack, idep_mesautil],
      link_with : [libasahi_compiler, libagx3b_disasm],
    ),
    suite : ['asahi'],
    protocol : 'gtest',
    timeout : 120,
  )

  test(
    'agx3_rt_core',
    executable(
      'agx3_rt_core_test',
      files(
        'agx3_rt_core.c',
        'agx3_binder.c',
        'test/test-agx3-rt-core.c',
      ),
      link_with : [libagx3_compose],
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_gen1_traversal',
    executable('agx3_gen1_traversal_test', files('test/test-gen1-traversal.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler]),
    suite : ['asahi'],
  )

  test(
    'agx3_rt_gen1_entry',
    executable(
      'agx3_rt_gen1_entry_test',
      files('test/test-agx3-rt-gen1-entry.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_rt_gen1_instance_push',
    executable(
      'agx3_rt_gen1_instance_push_test',
      files('test/test-agx3-rt-gen1-instance-push.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_scs_touch',
    executable(
      'agx3_scs_touch_test',
      files('test/test-agx3-scs-touch.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_rt_gen1_triangle',
    executable(
      'agx3_rt_gen1_triangle_test',
      files('test/test-agx3-rt-gen1-triangle.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_gen1_scs_sweep',
    executable(
      'agx3_gen1_scs_sweep_test',
      files('test/test-gen1-scs-sweep.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test('agx3_gen1_wait',
    executable('agx3_gen1_wait_test', files('test/test-gen1-wait.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler]), suite : ['asahi'])
  test(
    'agx3_gen1_ray_query',
    executable('agx3_gen1_ray_query_test', files('test/test-gen1-ray-query.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler]),
    suite : ['asahi'],
  )
  test(
    'agx3_gen1_rq_alias',
    executable(
      'agx3_gen1_rq_alias_test',
      files('test/test-gen1-rq-alias.cpp'),
      cpp_args : agx_test_cpp_args,
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
      dependencies : [idep_gtest, idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
    protocol : 'gtest',
  )
  test(
    'agx3_gen1_null_as',
    executable('agx3_gen1_null_as_test', files('test/test-gen1-null-as.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler]),
    suite : ['asahi'],
  )

  test(
    'agx3_gen1_terminate',
    executable('agx3_gen1_terminate_test', files('test/test-gen1-terminate.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler]),
    suite : ['asahi'],
  )

  test(
    'agx3_gen1_control',
    executable('agx3_gen1_control_test', files('test/test-gen1-control.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler]),
    suite : ['asahi'],
  )

  test(
    'agx3_gen1_scs_nir',
    executable(
      'agx3_gen1_scs_nir_test',
      files('test/test-gen1-scs-nir.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )
  test(
    'agx_nir_factor_loop_mac',
    executable(
      'agx_nir_factor_loop_mac_test',
      files('test/test-factor-loop-mac.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )
  test(
    'agx_nir_image_atomic_fences',
    executable(
      'agx_nir_image_atomic_fences_test',
      files('test/test-image-atomic-fences.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx_nir_merge_nested_early_exits',
    executable(
      'agx_nir_merge_nested_early_exits_test',
      files('test/test-merge-nested-early-exits.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx_nir_sink_branch_alu',
    executable(
      'agx_nir_sink_branch_alu_test',
      files('test/test-sink-branch-alu.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )
  test(
    'agx_nir_sink_loop_sample_uses',
    executable(
      'agx_nir_sink_loop_sample_uses_test',
      files('test/test-sink-loop-sample-uses.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )
  test(
    'agx_nir_pair_cond_tex',
    executable(
      'agx_nir_pair_cond_tex_test',
      files('test/test-pair-cond-tex.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )
  test(
    'agx_nir_batch_guarded_txf',
    executable(
      'agx_nir_batch_guarded_txf_test',
      files('test/test-batch-guarded-txf.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )
  test(
    'agx_nir_reassoc_loop_fma',
    executable(
      'agx_nir_reassoc_loop_fma_test',
      files('test/test-reassoc-loop-fma.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )
  test(
    'agx_nir_uniform_stride_chains',
    executable(
      'agx_nir_uniform_stride_chains_test',
      files('test/test-uniform-stride-chains.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_gen1_status',
    executable(
      'agx3_gen1_status_test',
      files('test/test-gen1-status.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_gen1_position_fetch',
    executable('agx3_gen1_position_fetch_test', files('test/test-gen1-position-fetch.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler]),
    suite : ['asahi'],
  )

  test(
    'agx3_g17p_task_kernel_shared',
    executable(
      'agx3_g17p_task_kernel_shared_test',
      files('test/test-agx3b-task-kernel-shared.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3_pso_compile_fastpath',
    executable(
      'agx3_pso_compile_fastpath_test',
      files('test/test-agx3-pso-compile-fastpath.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  agx3_pso_compile_wave2_test = executable(
    'agx3_pso_compile_wave2_test',
    files('test/test-agx3-pso-compile-wave2.c'),
    c_args : [c_msvc_compat_args, no_override_init_args],
    gnu_symbol_visibility : 'hidden',
    dependencies : [idep_nir, idep_mesautil],
    link_with : [libasahi_compiler],
  )

  test(
    'agx3_pso_compile_wave2',
    agx3_pso_compile_wave2_test,
    suite : ['asahi'],
  )

  test(
    'agx_nir_licm_sparse_liveness',
    agx3_pso_compile_wave2_test,
    args : ['--licm-sparse-liveness'],
    suite : ['asahi'],
  )

  test(
    'agx_lower_dot_4x8',
    executable(
      'agx_lower_dot_4x8_test',
      files('test/test-agx-lower-dot-4x8.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx_lower_interpolation',
    executable(
      'agx_lower_interpolation_test',
      files('test/test-agx-lower-interpolation.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx_uniform_idiv',
    executable(
      'agx_uniform_idiv_test',
      files('test/test-agx-uniform-idiv.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx_selected_gradient',
    executable(
      'agx_selected_gradient_test',
      files('test/test-selected-gradient.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx_unswitch_affine_bounds',
    executable(
      'agx_unswitch_affine_bounds_test',
      files('test/test-agx-unswitch-affine-bounds.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx_nir_opt_select_load',
    executable(
      'agx_nir_opt_select_load_test',
      files('test/test-opt-select-load.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx_nir_opt_factor_switch',
    executable(
      'agx_nir_opt_factor_switch_test',
      files('test/test-opt-factor-switch.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx_nir_opt_hoist_if_loads',
    executable(
      'agx_nir_opt_hoist_if_loads_test',
      files('test/test-opt-hoist-if-loads.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx_nir_opt_tail_merge_if',
    executable(
      'agx_nir_opt_tail_merge_if_test',
      files('test/test-opt-tail-merge-if.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_vtn, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx_nir_subsume_dom_ubo_bounds',
    executable(
      'agx_nir_subsume_dom_ubo_bounds_test',
      files('test/test-opt-subsume-uniform-bounds.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3b_compact_rq',
    executable(
      'agx3b_compact_rq_test',
      files('test/test-agx3b-compact-rq.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  # Each compact gen1 intersector body against the full body it is cut
  # from, instruction by instruction (mesa#2924).
  test(
    'agx3b_compact_bodies',
    executable(
      'agx3b_compact_bodies_test',
      files('test/test-agx3b-compact-bodies.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  # Register use against outstanding loads and discards in the gen1
  # intersector bodies as they are emitted.
  test(
    'agx3b_gen1_scoreboard',
    executable(
      'agx3b_gen1_scoreboard_test',
      files('test/test-agx3b-gen1-scoreboard.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler, libagx3_compose],
    ),
    suite : ['asahi'],
  )

  test(
    'agx3b_fadd_half_zero',
    executable(
      'agx3b_fadd_half_zero_test',
      files('test/test-agx3b-fadd-half-zero.cpp', '../lib/agx_chip.c'),
      cpp_args : agx_test_cpp_args,
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
      dependencies : [idep_gtest, idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
    protocol : 'gtest',
  )

  test(
    'agx3_16bit_tex',
    executable(
      'agx3_16bit_tex_test',
      files('test/test-agx3-16bit-tex.cpp', '../lib/agx_chip.c'),
      cpp_args : agx_test_cpp_args,
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
      dependencies : [idep_gtest, idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
    protocol : 'gtest',
  )

  test(
    'agx3b_subgroup_partitioned',
    executable(
      'agx3b_subgroup_partitioned_test',
      files('test/test-agx3b-subgroup-partitioned.cpp', '../lib/agx_chip.c'),
      cpp_args : agx_test_cpp_args,
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
      dependencies : [idep_gtest, idep_nir, idep_vtn, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
    protocol : 'gtest',
  )

  test(
    'agx_cse_guarded_ifs',
    executable(
      'agx_cse_guarded_ifs_test',
      files('test/test-cse-guarded-ifs.cpp', '../lib/agx_chip.c'),
      cpp_args : agx_test_cpp_args,
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
      dependencies : [idep_gtest, idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
    protocol : 'gtest',
  )

  test(
    'agx_opt_readonly_array_copies',
    executable(
      'agx_opt_readonly_array_copies_test',
      files('test/test-opt-readonly-array-copies.cpp', '../lib/agx_chip.c'),
      cpp_args : agx_test_cpp_args,
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
      dependencies : [idep_gtest, idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
    protocol : 'gtest',
  )

  test(
    'agx_morton_twiddle_gen9',
    executable(
      'agx_morton_twiddle_gen9_test',
      files('test/test-morton-twiddle-gen9.c', '../lib/agx_chip.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
      dependencies : [idep_nir, idep_mesautil, idep_libagx],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx_frag_sidefx_helper_writes',
    executable(
      'agx_frag_sidefx_helper_writes_test',
      files('test/test-frag-sidefx-helper-writes.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
      dependencies : [idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
  )

  test(
    'agx_nir_opt_narrow_widening_phis',
    executable(
      'agx_nir_opt_narrow_widening_phis_test',
      files('test/test-narrow-widening-phis.cpp', '../lib/agx_chip.c'),
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
      dependencies : [idep_gtest, idep_nir, idep_mesautil, idep_libagx],
      link_with : [libasahi_compiler, libagx3_compose],
    ),
    suite : ['asahi'],
  )

  test(
    'agx_opt_divergent_atomics',
    executable(
      'agx_opt_divergent_atomics_test',
      files('test/test-opt-divergent-atomics.c', '../lib/agx_chip.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
      dependencies : [idep_nir, idep_mesautil, idep_libagx],
      link_with : [libasahi_compiler, libagx3_compose],
    ),
    suite : ['asahi'],
  )

  test(
    'agx_late_extract_scalarize',
    executable(
      'agx_late_extract_scalarize_test',
      files('test/test-late-extract-scalarize.cpp', '../lib/agx_chip.c'),
      cpp_args : agx_test_cpp_args,
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
      dependencies : [idep_gtest, idep_nir, idep_mesautil],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
    protocol : 'gtest',
  )

  # R75: random small-shader fuzz for the AGX3 packer (host-side, no GPU
  # needed). Builder-level IR through agx3_pack_binary; a reject is a fail.
  # The meson test runs strict in-domain mode (-x); edge probing stays
  # available by hand via -s/-n/-e/-v.
  test(
    'agx3_pack_fuzz',
    executable(
      'agx3_fuzz',
      files('test/fuzz-agx3-pack.c'),
      c_args : [c_msvc_compat_args, no_override_init_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [inc_include, inc_src],
      dependencies : [idep_nir, idep_agx_opcodes_h, idep_agx_builder_h,
                      idep_mesautil, idep_libagx],
      link_with : [libasahi_compiler],
    ),
    suite : ['asahi'],
    args : ['-n', '4096', '-e', 'all', '-x'],
  )
endif
