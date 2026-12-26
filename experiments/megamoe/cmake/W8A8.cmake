# Both compiler passes and the host tests use this exact include order.
# A quoted include searches the including file's directory before -I. Shared
# files therefore use root-qualified paths for variant-specific dependencies.
function(megamoe_w8a8_include_dirs variant out)
    if(NOT variant MATCHES "^(native|flexbal)$")
        message(FATAL_ERROR "Unknown W8A8 training variant: ${variant}")
    endif()
    set(src "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../csrc")
    set(dirs)
    foreach(layer IN ITEMS "${src}/w8a8/${variant}" "${src}/w8a8/common" "${src}")
        set(kernels "${layer}/kernels/mega_moe")
        list(APPEND dirs "${layer}" "${kernels}" "${kernels}/common"
            "${kernels}/catlass_gmm" "${kernels}/epilogue" "${kernels}/epilogue/activation" "${kernels}/stage")
    endforeach()
    set(${out} "${dirs}" PARENT_SCOPE)
endfunction()

# Keep separate objects, symbol prefixes and extension names for the two ABIs.
function(megamoe_w8a8_variant variant)
    set(root "${CMAKE_CURRENT_BINARY_DIR}/w8a8/${variant}")
    set(core "${CMAKE_CURRENT_SOURCE_DIR}/csrc")
    set(src "${core}/w8a8/${variant}")
    megamoe_w8a8_include_dirs("${variant}" includes)
    set(entries mega_moe_w8a8_forward mega_moe_w8a8_backward)
    set(host "${src}/bindings.cpp" "${src}/forward.cpp" "${src}/backward.cpp" "${src}/plan_quantized.cpp")
    set(w8_inference 0)
    set(symbols mega_moe_w8a8_training_forward mega_moe_w8a8_training_forward_do
        mega_moe_w8a8_backward mega_moe_w8a8_backward_do)
    if(variant STREQUAL "flexbal")
        # W4 belongs to the core module. Only full contains the W8 inference
        # Wave with fused shared experts, row-major weights and UDMA staging.
        if(DEEPEP_MEGAMOE_BUILD_MODE STREQUAL "full")
            set(w8_inference 1)
            list(APPEND entries mega_moe_w8a8_inference)
        endif()
        # StageMxReplica lives in moonep_rank. Only legacy placement
        # requires mega_moe_balance and the matching Host calls.
        if(NOT DEEPEP_MEGAMOE_BUILD_MODE MATCHES "^flexbal_")
            list(APPEND entries mega_moe_balance)
        endif()
        list(APPEND entries moonep_rank)
        list(APPEND host "${core}/balance.cpp")
        list(APPEND symbols mega_moe_moonep_placement moonep_placement_do mega_moe_moonep_rank
            moonep_rank_budget_do mega_moe_stage_mx_replica stage_mx_replica_do)
    endif()
    set(definitions)
    if(variant STREQUAL "flexbal")
        # The shared planner and balance sources must see the same ABI on both sides.
        list(APPEND definitions DEEPEP_MEGAMOE_W8A8_FLEXBAL=1)
    endif()
    foreach(symbol IN LISTS symbols)
        list(APPEND definitions "${symbol}=${variant}_${symbol}")
    endforeach()
    set(flags -DDEEPEP_MEGAMOE_TRAIN_ONLY=1)
    foreach(definition IN LISTS definitions)
        list(APPEND flags "-D${definition}")
    endforeach()
    foreach(path IN LISTS includes)
        list(APPEND flags "-I${path}")
    endforeach()
    set(objects)
    foreach(entry IN LISTS entries)
        set(object "${root}/${entry}.o")
        if(entry MATCHES "^(mega_moe_balance|moonep_rank)$")
            set(source "${core}/kernels/mega_moe/${entry}.cpp")
        else()
            set(source "${src}/kernels/mega_moe/${entry}.cpp")
        endif()
        set(entry_flags ${flags})
        if(entry STREQUAL "mega_moe_w8a8_inference")
            list(REMOVE_ITEM entry_flags -DDEEPEP_MEGAMOE_TRAIN_ONLY=1)
        endif()
        megamoe_device_object("${object}" "${source}" ${entry_flags} ${megamoe_device_flags})
        if(entry MATCHES "^mega_moe_w8a8_(forward|backward)$")
            set(direction "${CMAKE_MATCH_1}")
            set(check "megamoe_check_w8a8_${direction}")
            set(compile "megamoe_objects_w8a8_${direction}")
            # Syntax-only checks cannot populate or invalidate the object
            # cache. Prebuilds use exactly the wheel's depfile/object rule.
            add_custom_target(${check}_${variant}
                COMMAND "${BISHENG}" ${flags} ${megamoe_device_flags} -fsyntax-only "${source}"
                WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" VERBATIM)
            add_custom_target(${compile}_${variant} DEPENDS "${object}")
            add_dependencies(${check} ${check}_${variant})
            add_dependencies(${compile} ${compile}_${variant})
        endif()
        list(APPEND objects "${object}")
    endforeach()

    set(target "megamoe_w8a8_${variant}")
    set(module "_${variant}_C")
    set(soname "lib${target}.so")
    if(w8a8_primary AND variant STREQUAL "flexbal")
        set(module "_C")
        set(soname "libmegamoe_kernel.so")
    endif()
    set(library "${root}/${soname}")
    # Re-link when a narrower mode removes an object from the input list.
    file(GENERATE OUTPUT "${root}/kernel.entries" CONTENT "${objects}\n")
    add_custom_command(OUTPUT "${library}"
        COMMAND "${BISHENG}" -shared --cce-fatobj-link ${objects}
        "-L${ASCEND_HOME_PATH}/lib64" "-L${SHMEM_ROOT}/lib"
        -Wl,--no-as-needed -lruntime -lascendcl -lshmem -lgraph_base -ltiling_api -lplatform -lregister -ldl
        -Wl,--as-needed -lstdc++ -lm "-Wl,-rpath,$ORIGIN" "-Wl,-soname,${soname}" -o "${library}"
        DEPENDS ${objects} "${root}/kernel.entries" VERBATIM)
    add_custom_target(${target}_device DEPENDS "${library}")
    pybind11_add_module(${target} ${host})
    add_dependencies(${target} ${target}_device)
    set_target_properties(${target} PROPERTIES OUTPUT_NAME "${module}"
        INSTALL_RPATH "$ORIGIN" INSTALL_RPATH_USE_LINK_PATH FALSE)
    target_include_directories(${target} PRIVATE ${includes} ${quantized_include_dirs} ${bf16_include_dirs}
        ${TORCH_INCLUDE_DIRS} "${TORCH_NPU_PATH}/include" "${TORCH_NPU_PATH}/..")
    separate_arguments(torch_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
    target_compile_options(${target} PRIVATE ${torch_flags} -O2 -fstack-protector-strong)
    target_compile_definitions(${target} PRIVATE ${megamoe_definitions} ${bf16_definitions} ${definitions}
        DEEPEP_MEGAMOE_PY_MODULE=${module}
        DEEPEP_MEGAMOE_BUILD_MODE="${DEEPEP_MEGAMOE_BUILD_MODE}" DEEPEP_MEGAMOE_BUILD_INFERENCE=${w8_inference}
        DEEPEP_MEGAMOE_BUILD_W8A8_TRAIN=1 DEEPEP_MEGAMOE_BUILD_BF16_TRAIN=0)
    target_link_libraries(${target} PRIVATE ${TORCH_LIBRARIES} "${TORCH_PYTHON_LIBRARY}"
        "${DEEPEP_TORCH_NPU}" "${library}" shmem ascendcl ascend_runtime platform tiling_api)
    target_link_directories(${target} PRIVATE "${ASCEND_HOME_PATH}/lib64")
    target_link_options(${target} PRIVATE -Wl,-z,relro,-z,now,-z,noexecstack)
    install(TARGETS ${target} LIBRARY DESTINATION ../deep_ep_experimental/megamoe)
    install(FILES "${library}" DESTINATION ../deep_ep_experimental/megamoe)
endfunction()
