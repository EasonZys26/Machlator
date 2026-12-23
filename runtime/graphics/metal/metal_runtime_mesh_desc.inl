// Part of metal_runtime.cpp. Mesh pipelines (MTLMeshRenderPipelineDescriptor): not drawn yet. What a game gives them is
// written down here, so that they can be built: with "Shader debugging" on the AIR of the object, mesh and fragment
// functions and of those linked to them goes into the run's shader folder. Assassin's Creed Shadows (2026-12-23) draws its
// ground this way: tessellation as Apple's Metal Shader Converter puts it into an object and a mesh function.
//
// The answers are what an unknown method's were: no pipeline, no error, a draw without effect.

namespace meshdesc {

struct Desc : objc::ObjcObject {  // an instance starts zeroed
    objc::ObjcObject* fn[3];      // object, mesh, fragment
    objc::ObjcObject* linked[3];  // MTLLinkedFunctions of each
};
constexpr const char* kStage[3] = {"object", "mesh", "fragment"};

void desc_dtor(objc::ObjcObject* o) {
    auto* d = static_cast<Desc*>(o);
    for (auto*& f : d->fn) rt::set_retained(f, nullptr);
    for (auto*& l : d->linked) rt::set_retained(l, nullptr);
}

std::string fn_text(const MlrMTLFunction* f) {
    return f->meta.name + " " + shader_stage_tag(f->meta.stage) + ":" + shader_hash_hex(f->meta, 6);
}

void* new_pipeline_state(MlrMTLDevice*, objc::SEL, Desc* d, uint64_t /*options*/, void** /*reflection*/, void** /*error*/) {
    static std::atomic<uint32_t> s_asked{0};
    const uint32_t n = s_asked.fetch_add(1, std::memory_order_relaxed) + 1;
    if (!d || n > 1024) return nullptr;
    std::vector<MlrMTLFunction*> all;
    std::string text;
    for (int i = 0; i < 3; ++i) {
        std::vector<MlrMTLFunction*> fns{valid_fn(static_cast<MlrMTLFunction*>(d->fn[i]))};
        for (MlrMTLFunction* f : rt::linked_functions_of(d->linked[i])) fns.push_back(f);
        text += std::string(i ? "; " : "") + kStage[i] + " " + (fns[0] ? fn_text(fns[0]) : "none");
        for (size_t k = 1; k < fns.size(); ++k) text += (k == 1 ? " with " : ", ") + (fns[k] ? fn_text(fns[k]) : "?");
        for (MlrMTLFunction* f : fns) {
            if (f) all.push_back(f);
        }
    }
    if (n <= 64 || (n & (n - 1)) == 0) {
        MLR_LOGW(kTag, "Mesh pipeline #%u cannot be built yet, nothing is drawn with it: %s", n, text.c_str());
    }
    if (g_debug_opts.dump_all_fallback_air) {
        std::lock_guard lock(g_dump_mtx);
        for (MlrMTLFunction* f : all) dump_function_locked(f, "mesh pipeline");
    } else if (n == 1) {
        MLR_LOGW(kTag, "Mesh pipelines: their functions are saved with \"Shader debugging\" on");
    }
    return nullptr;
}

void draw_threadgroups(MlrMTLRenderCommandEncoder*, objc::SEL, MTLSize groups, MTLSize per_object, MTLSize per_mesh) {
    static std::atomic<uint64_t> s_draws{0};
    const uint64_t n = s_draws.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n > 16 && (n & (n - 1)) != 0) return;
    const auto u = [](auto v) { return static_cast<unsigned long long>(v); };
    MLR_LOGW(kTag, "drawMeshThreadgroups #%llu left out: %llu x %llu x %llu object threadgroups of %llu x %llu x %llu, mesh "
             "threadgroups of %llu x %llu x %llu", u(n), u(groups.width), u(groups.height), u(groups.depth),
             u(per_object.width), u(per_object.height), u(per_object.depth), u(per_mesh.width), u(per_mesh.height),
             u(per_mesh.depth));
}

// Before the first mesh pipeline of the run, not at the start: a program that asks whether the device knows the method, or
// looks the class up by its name, gets the answer it always got.
void offer_methods() {
    static std::once_flag s_once;
    std::call_once(s_once, [] {
        objc::register_method(g_cls_device, "newRenderPipelineStateWithMeshDescriptor:options:reflection:error:",
                              reinterpret_cast<objc::IMP>(&new_pipeline_state));
        objc::register_method(g_cls_render_enc,
                              "drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:",
                              reinterpret_cast<objc::IMP>(&draw_threadgroups));
    });
}

template <int kIndex, bool kLinked>
void set_part(Desc* d, objc::SEL, objc::ObjcObject* v) {
    if (!d) return;
    offer_methods();
    objc::set_object_dtor(d, &desc_dtor);
    rt::set_retained(kLinked ? d->linked[kIndex] : d->fn[kIndex], v);
}

void register_classes(loader::SymbolResolver& resolver, objc::ObjcClass* nsobj) {
    static objc::ObjcClass* const s_cls = objc::register_class("MlrMTLMeshRenderPipelineDescriptor", nsobj, sizeof(Desc));
    const auto on = [](const char* sel, void (*fn)(Desc*, objc::SEL, objc::ObjcObject*)) {
        objc::register_method(s_cls, sel, reinterpret_cast<objc::IMP>(fn));
    };
    on("setObjectFunction:", &set_part<0, false>);
    on("setMeshFunction:", &set_part<1, false>);
    on("setFragmentFunction:", &set_part<2, false>);
    on("setObjectLinkedFunctions:", &set_part<0, true>);
    on("setMeshLinkedFunctions:", &set_part<1, true>);
    on("setFragmentLinkedFunctions:", &set_part<2, true>);
    resolver.register_host_library_symbol("Metal", "_OBJC_CLASS_$_MTLMeshRenderPipelineDescriptor", s_cls);
    resolver.register_host_library_symbol("Metal", "_OBJC_METACLASS_$_MTLMeshRenderPipelineDescriptor", s_cls->isa);
}

}  // namespace meshdesc
