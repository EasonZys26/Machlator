// What a render pipeline is built from, apart from the pipeline state object that asks for it: a background thread can
// go on building after the game has released that object. Included by metal_runtime_pso_library.inl after
// compile_graphics_pipeline_for_rp, before metal_runtime_pso_gpl.inl.

// A function kept alive for a build.
struct HeldFunction {
    MlrMTLFunction* fn = nullptr;
    HeldFunction() = default;
    explicit HeldFunction(MlrMTLFunction* f) { hold_function(fn, f); }
    HeldFunction(const HeldFunction& o) { hold_function(fn, o.fn); }
    HeldFunction(HeldFunction&& o) noexcept : fn(std::exchange(o.fn, nullptr)) {}
    HeldFunction& operator=(HeldFunction o) noexcept {
        std::swap(fn, o.fn);
        return *this;
    }
    ~HeldFunction() { hold_function(fn, nullptr); }
};

struct GfxBuild {
    HeldFunction vs, fs;
    bool raster = true;
    RtSignature sig;
    BlendStates blend{};
    VkPipelineLayout layout = VK_NULL_HANDLE;  // shared, like the render pass and the vertex input: they live as long
    VkRenderPass rp = VK_NULL_HANDLE;          // as the process
    const VertexInputState* vin = nullptr;
    bool clamp = false;     // static depth clamp (g_static_depth_clamp)
    bool debug_vs = false;  // the full-screen debug vertex stage
    uint8_t vis_fs = kVisFsNone;  // visibility marking: replace the fragment stage (kVisFsStore / kVisFsCount)
    VkPrimitiveTopology topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    bool tess = false;
    TessPipelineConfig tess_cfg{};
    InstuStateRef instu;      // uniform-instance variant: patch state, and a reference keeping it alive for the build
    bool not_cached = false;  // the driver's pipeline cache was asked: it does not have this pipeline
    bool linked = false;      // result: linked from libraries, the full compile is still to come
};

// The patched vertex words of a uniform-instance build, made once per pipeline state on the thread of its first such
// build. False = never eligible again (the pipeline state keeps the refusal); its draws use the ordinary pipeline.
bool instu_prepare_build(GfxBuild& b) {
    InstuPatchState* st = b.instu.get();
    if (!st) return false;
    if (st->patch_status.load(std::memory_order_acquire) == 1) return true;
    if (st->patch_status.load(std::memory_order_acquire) == 2) return false;
    std::lock_guard lock(st->patch_mtx);
    if (st->patch_status.load(std::memory_order_acquire) == 1) return true;
    if (st->patch_status.load(std::memory_order_acquire) == 2) return false;
    std::vector<uint32_t> input, patched;
    std::string why;
    bool ok = fn_words_for_compile(b.vs.fn, input);
    if (!ok) {
        why = "the vertex shader's SPIR-V cannot be read back";
    } else if (st->merge) {
        std::vector<uint32_t> fs;
        ok = fn_words_for_compile(b.fs.fn, fs);
        if (ok) {
            st->fs_live = spirv_live_push_buffers(fs, static_cast<uint32_t>(offsetof(PushConstantsData, bufs_b) / 8));
            ok = spirv_make_draw_merge(input, kPcInstuOffset, st->has_attr ? st->attr_location : kNoMergeAttr, patched, why);
        } else {
            why = "the fragment shader's SPIR-V cannot be read back";
        }
        if (ok) {
            MLR_LOGI(kTag, "Draw merging: vs=%s fs=%s can be merged (fragment buffers in use: 0x%x%s)", fn_tag(b.vs.fn),
                     fn_tag(b.fs.fn), st->fs_live, st->any_order ? ", in any order" : "");
        }
    } else {
        const UniformInstanceLayout layout{kPcInstuOffset, static_cast<uint32_t>(offsetof(PushConstantsData, instu_instance)),
                                           static_cast<uint32_t>(offsetof(PushConstantsData, instu_base_instance))};
        ok = spirv_make_uniform_instance(input, st->attr_locations, layout, patched, why);
    }
    if (ok && !patched.empty()) {
        st->words = std::move(patched);
        st->patch_status.store(1, std::memory_order_release);
        return true;
    }
    if (why.empty()) why = ok ? "the patcher returned empty SPIR-V" : "no reason given";
    st->patch_why = why;
    st->patch_status.store(2, std::memory_order_release);
    const uint64_t n = g_instu_refused.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 10) {
        MLR_LOGI(kTag, "%s patch refused #%llu for vs=%s: %s",
                 st->merge ? "Draw merging" : "Uniform instance", static_cast<unsigned long long>(n),
                 fn_tag(b.vs.fn), why.c_str());
    }
    return false;
}

// The pipeline state's build for a pass with the formats `sig`: its own, or those of the pass it is used in.
GfxBuild gfx_build_of(const MlrMTLRenderPipelineState* pso, const RtSignature& sig) {
    GfxBuild b;
    b.vs = HeldFunction(pso->vertex_fn);
    b.fs = HeldFunction(pso->fragment_fn);
    b.raster = pso->rasterization_enabled;
    b.sig = sig;
    b.blend = pso->blend;
    b.layout = pso->pipeline_layout;
    b.rp = sig == pso->sig ? pso->render_pass : compat_render_pass(sig);
    b.vin = pso->vertex_input;
    b.tess = pso->tess;
    b.tess_cfg = pso->tess_cfg;
    return b;
}

// The whole pipeline at once, on this thread. cache_only: only if the driver's cache has it.
VkPipeline gfx_build_full(const GfxBuild& b, bool cache_only, bool no_stub_retry) {
    t_variant_topology = b.topo;
    const std::vector<uint32_t>* instu_words = nullptr;
    if (InstuPatchState* st = b.instu.get()) {
        if (st->patch_status.load(std::memory_order_acquire) == 1) instu_words = &st->words;
    }
    const VkPipeline p = compile_graphics_pipeline_for_rp(b.vs.fn, b.fs.fn, b.raster, b.sig, b.blend, b.layout, b.rp, b.vin,
                                                          b.debug_vs, b.clamp, cache_only, no_stub_retry, instu_words,
                                                          b.vis_fs);
    t_variant_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    return p;
}