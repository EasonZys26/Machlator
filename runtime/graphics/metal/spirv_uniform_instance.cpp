#include "spirv_uniform_instance.hpp"

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace machlator::gfx::metal {
namespace {

constexpr uint32_t kSpirvMagic = 0x07230203u;
constexpr uint32_t kMaxIdBound = 0x3fffffu;  // universal limit on ids
constexpr size_t kMaxAttributes = 32;

// SPIR-V opcodes the pass reads or writes.
enum : uint16_t {
    kOpName = 5, kOpLine = 8, kOpExtension = 10, kOpExtInst = 12, kOpMemoryModel = 14, kOpEntryPoint = 15,
    kOpCapability = 17, kOpTypeInt = 21, kOpTypeVector = 23, kOpTypeArray = 28, kOpTypeRuntimeArray = 29,
    kOpTypeStruct = 30, kOpTypePointer = 32, kOpTypeFunction = 33, kOpConstant = 43, kOpFunction = 54,
    kOpFunctionEnd = 56, kOpFunctionCall = 57, kOpVariable = 59, kOpLoad = 61, kOpStore = 62, kOpCopyMemory = 63,
    kOpCopyMemorySized = 64, kOpAccessChain = 65, kOpInBoundsAccessChain = 66, kOpArrayLength = 68,
    kOpDecorate = 71, kOpMemberDecorate = 72, kOpGroupDecorate = 74, kOpVectorShuffle = 79,
    kOpCompositeConstruct = 80, kOpCompositeExtract = 81, kOpCompositeInsert = 82, kOpCopyObject = 83,
    kOpConvertUToPtr = 120, kOpBitcast = 124, kOpLoopMerge = 246, kOpSelectionMerge = 247, kOpLabel = 248,
    kOpBranchConditional = 250, kOpSwitch = 251, kOpDecorateId = 332, kOpDecorateString = 5632,
};

enum : uint32_t {
    kCapInt64 = 11, kCapPhysicalStorageBuffer = 5347, kAddressingPhysical64 = 5348, kModelVertex = 0,
    kStorageInput = 1, kStoragePushConstant = 9, kStoragePhysical = 5349, kDecBlock = 2, kDecBuiltIn = 11,
    kDecNonWritable = 24, kDecLocation = 30, kDecComponent = 31, kDecOffset = 35, kBuiltInInstanceIndex = 43,
    kBuiltInBaseInstance = 4425, kMemoryAligned = 2,
};

struct Inst {
    size_t off;
    uint16_t op;
    uint16_t wc;
    int func;  // index of the enclosing function, -1 at module scope
};

using Words = std::vector<uint32_t>;

void emit(Words& dst, uint16_t op, std::initializer_list<uint32_t> ops) {
    dst.push_back((static_cast<uint32_t>(ops.size() + 1) << 16) | op);
    dst.insert(dst.end(), ops);
}

bool has_string(const uint32_t* w, size_t n, const char* s) {
    for (size_t i = 0; i < n * 4; ++i, ++s) {
        const char c = static_cast<char>((w[i / 4] >> (8 * (i % 4))) & 0xff);
        if (c != *s) return false;
        if (c == '\0') return true;
    }
    return false;
}

// Whether word i of a function body instruction can name a variable or pointer. Literal operands are
// excluded for the common instructions; an unlisted literal can only cause a refusal.
bool may_be_id(uint16_t op, size_t i) {
    switch (op) {
        case kOpLine: return false;
        case kOpExtInst: return i != 4;
        case kOpLoad: return i <= 3;
        case kOpStore:
        case kOpCopyMemory: return i <= 2;
        case kOpCopyMemorySized:
        case kOpCompositeExtract:
        case kOpArrayLength:
        case kOpBranchConditional: return i <= 3;
        case kOpCompositeInsert:
        case kOpVectorShuffle: return i <= 4;
        case kOpVariable:
        case kOpFunction: return i != 3;
        case kOpSelectionMerge: return i <= 1;
        case kOpLoopMerge:
        case kOpSwitch: return i <= 2;
        case 87: case 88: case 91: case 92: case 95: case 98: return i != 5;    // image ops: operand mask
        case 89: case 90: case 93: case 94: case 96: case 97: return i != 6;
        case 99: return i != 4;
        default: return true;
    }
}

class Patcher {
public:
    Patcher(const Words& in, const std::vector<uint32_t>& locations, const UniformInstanceLayout& layout)
        : in_(in), locations_(locations), layout_(layout) {}

    bool run(Words& out, std::string& why) {
        const bool ok = parse() && check_module() && collect_inputs() && collect_uses() && check_push_block();
        if (ok) rewrite(out);
        else why = why_;
        return ok;
    }

private:
    struct IntType { uint32_t width, is_signed; };
    struct VecType { uint32_t component, count; };
    struct PtrType { uint32_t storage, pointee; };
    struct Constant { uint32_t type, value; };

    // An input variable to be removed.
    struct Input {
        uint32_t id = 0, type = 0;
        uint32_t scalar = 0, count = 1;  // component type; count 1 means a scalar
        bool is_signed = false;
        int member = 0;       // index among the appended push constant members
        bool is_attr = false;
        size_t loads = 0;
        uint32_t value = 0;   // id of the value loaded once at function entry
    };
    struct Chain { size_t input; uint32_t component; };

    bool fail(const char* reason) {
        why_ = reason;
        return false;
    }
    const uint32_t* words(const Inst& i) const { return in_.data() + i.off; }
    uint32_t new_id() { return bound_++; }

    bool parse() {
        if (in_.size() < 5 || in_[0] != kSpirvMagic) return fail("not a SPIR-V module");
        bound_ = in_[3];
        if (bound_ == 0 || bound_ > kMaxIdBound) return fail("id bound out of range");
        int func = -1, funcs = 0;
        for (size_t off = 5; off < in_.size();) {
            const uint16_t wc = static_cast<uint16_t>(in_[off] >> 16);
            const uint16_t op = static_cast<uint16_t>(in_[off] & 0xffff);
            if (wc == 0 || wc > in_.size() - off) return fail("truncated instruction");
            const uint32_t* w = in_.data() + off;
            if (op == kOpFunction) {
                if (func >= 0 || wc < 5) return fail("malformed function");
                func = funcs++;
                functions_[w[2]] = func;
                if (first_function_ == SIZE_MAX) first_function_ = insts_.size();
            }
            insts_.push_back({off, op, wc, func});
            if (op == kOpFunctionEnd) {
                if (func < 0) return fail("malformed function");
                func = -1;
            }
            off += wc;
        }
        if (func >= 0) return fail("unterminated function");
        return true;
    }

    bool check_module() {
        bool int64_cap = false, psb_cap = false, psb_ext = false, physical = false;
        size_t entry_points = 0;
        uint32_t entry_id = 0;
        for (const Inst& i : insts_) {
            const uint32_t* w = words(i);
            switch (i.op) {
                case kOpCapability:
                    if (i.wc >= 2) int64_cap |= w[1] == kCapInt64, psb_cap |= w[1] == kCapPhysicalStorageBuffer;
                    break;
                case kOpExtension:
                    psb_ext |= has_string(w + 1, i.wc - 1, "SPV_KHR_physical_storage_buffer");
                    break;
                case kOpMemoryModel: physical = i.wc >= 2 && w[1] == kAddressingPhysical64; break;
                case kOpEntryPoint:
                    if (i.wc < 4 || w[1] != kModelVertex) return fail("not a vertex shader");
                    ++entry_points;
                    entry_id = w[2];
                    break;
                case kOpFunctionCall:
                    if (i.wc < 4 || !functions_.count(w[3])) return fail("call to a missing function");
                    break;
                case kOpTypeInt:
                    if (i.wc == 4) ints_[w[1]] = {w[2], w[3]};
                    break;
                case kOpTypeVector:
                    if (i.wc == 4) vectors_[w[1]] = {w[2], w[3]};
                    break;
                case kOpTypePointer:
                    if (i.wc == 4) pointers_[w[1]] = {w[2], w[3]};
                    break;
                case kOpConstant:
                    if (i.wc == 4) constants_[w[2]] = {w[1], w[3]};
                    break;
                default: break;
            }
        }
        if (entry_points != 1) return fail("expected exactly one entry point");
        if (!int64_cap) return fail("Int64 capability missing");
        if (!psb_cap) return fail("PhysicalStorageBufferAddresses capability missing");
        if (!psb_ext && in_[1] < 0x00010500u) return fail("SPV_KHR_physical_storage_buffer extension missing");
        if (!physical) return fail("addressing model is not PhysicalStorageBuffer64");
        const auto f = functions_.find(entry_id);
        if (f == functions_.end()) return fail("entry point function missing");
        entry_func_ = f->second;
        return true;
    }

    bool collect_inputs() {
        if (locations_.size() > kMaxAttributes) return fail("too many attribute locations");
        for (size_t k = 0; k < locations_.size(); ++k)
            for (size_t j = 0; j < k; ++j)
                if (locations_[j] == locations_[k]) return fail("duplicate attribute location");

        std::unordered_map<uint32_t, uint32_t> location, builtin;
        std::unordered_set<uint32_t> component;
        for (const Inst& i : insts_) {
            const uint32_t* w = words(i);
            if (i.op != kOpDecorate || i.wc < 3) continue;
            if (w[2] == kDecLocation && i.wc >= 4) location[w[1]] = w[3];
            if (w[2] == kDecBuiltIn && i.wc >= 4) builtin[w[1]] = w[3];
            if (w[2] == kDecComponent) component.insert(w[1]);
        }
        const int attrs = static_cast<int>(locations_.size());
        for (const Inst& i : insts_) {
            const uint32_t* w = words(i);
            if (i.op != kOpVariable || i.func >= 0 || i.wc < 4 || w[3] != kStorageInput) continue;
            Input in;
            in.id = w[2];
            const auto b = builtin.find(in.id);
            const auto loc = location.find(in.id);
            if (b != builtin.end()) {
                if (b->second == kBuiltInInstanceIndex) in.member = attrs;
                else if (b->second == kBuiltInBaseInstance) in.member = attrs + 1;
                else continue;
            } else {
                if (loc == location.end()) continue;
                const auto it = std::find(locations_.begin(), locations_.end(), loc->second);
                if (it == locations_.end()) continue;
                in.member = static_cast<int>(it - locations_.begin());
                in.is_attr = true;
                if (component.count(in.id)) return fail("attribute with a Component decoration");
            }
            const auto p = pointers_.find(w[1]);
            if (p == pointers_.end() || p->second.storage != kStorageInput) return fail("bad input variable type");
            in.type = in.scalar = p->second.pointee;
            const auto v = vectors_.find(in.type);
            if (v != vectors_.end()) {
                if (!in.is_attr || v->second.count < 2 || v->second.count > 4) return fail("unsupported input type");
                in.scalar = v->second.component;
                in.count = v->second.count;
            }
            const auto t = ints_.find(in.scalar);
            if (t == ints_.end() || t->second.width != 32) return fail("input is not a 32-bit integer");
            in.is_signed = t->second.is_signed != 0;
            if (!input_index_.emplace(in.id, inputs_.size()).second) return fail("duplicate input id");
            inputs_.push_back(in);
        }
        return true;
    }

    // Every use of a removed variable must be a load, or a constant access chain that is only loaded.
    bool collect_uses() {
        for (size_t n = 0; n < insts_.size(); ++n) {
            const Inst& i = insts_[n];
            const uint32_t* w = words(i);
            if (i.op == kOpGroupDecorate) {
                for (size_t k = 2; k < i.wc; ++k)
                    if (input_index_.count(w[k])) return fail("input uses a decoration group");
                continue;
            }
            if (i.func < 0 && i.op != kOpExtInst && i.op != kOpVariable) continue;
            const bool is_chain = (i.op == kOpAccessChain || i.op == kOpInBoundsAccessChain) && i.wc >= 4;
            for (size_t k = 1; k < i.wc; ++k) {
                if (!may_be_id(i.op, k) || (i.op == kOpVariable && k == 2)) continue;  // its own definition
                const auto var = input_index_.find(w[k]);
                const auto chain = chains_.find(w[k]);
                if (var == input_index_.end() && chain == chains_.end()) continue;
                if (is_chain && k == 2 && chain != chains_.end()) return fail("duplicate access chain id");
                const bool load = i.op == kOpLoad && k == 3 && i.wc >= 4;
                if (!load && !(is_chain && k == 3 && var != input_index_.end()))
                    return fail("input used other than by OpLoad");
                if (i.func != entry_func_) return fail("input used outside the entry point function");
                if (load) {
                    Input& in = inputs_[var != input_index_.end() ? var->second : chain->second.input];
                    const uint32_t expected = var != input_index_.end() ? in.type : in.scalar;
                    if (w[1] != expected) return fail("load type does not match the input");
                    ++in.loads;
                    loads_[n] = var != input_index_.end() ? Chain{var->second, UINT32_MAX} : chain->second;
                } else {
                    Input& in = inputs_[var->second];
                    if (i.wc != 5 || in.count < 2) return fail("unsupported access chain into input");
                    const auto c = constants_.find(w[4]);
                    if (c == constants_.end() || !ints_.count(c->second.type) || c->second.value >= in.count)
                        return fail("access chain index is not a constant in range");
                    if (input_index_.count(w[2]) || !chains_.emplace(w[2], Chain{var->second, c->second.value}).second)
                        return fail("duplicate access chain id");
                    removed_insts_.insert(n);
                }
            }
        }
        for (const Input& in : inputs_)
            if (in.loads && in.member != static_cast<int>(locations_.size()) + 1) return true;
        return fail("no instance input");
    }

    bool check_push_block() {
        size_t variables = 0;
        for (const Inst& i : insts_) {
            const uint32_t* w = words(i);
            if (i.op != kOpVariable || i.wc < 4 || w[3] != kStoragePushConstant) continue;
            ++variables;
            push_var_ = w[2];
            push_ptr_ = w[1];
        }
        if (variables != 1) return fail("expected exactly one push constant block");
        const auto p = pointers_.find(push_ptr_);
        if (p == pointers_.end() || p->second.storage != kStoragePushConstant) return fail("bad push constant type");
        struct_id_ = p->second.pointee;
        for (size_t n = 0; n < insts_.size(); ++n)
            if (insts_[n].op == kOpTypeStruct && insts_[n].wc >= 2 && words(insts_[n])[1] == struct_id_) struct_inst_ = n;
        if (struct_inst_ == SIZE_MAX) return fail("push constant block is not a struct");
        const Inst& s = insts_[struct_inst_];
        members_ = s.wc - 2;
        if (members_ == 0) return fail("empty push constant block");
        u64_ = words(s)[2];
        const auto t = ints_.find(u64_);
        if (t == ints_.end() || t->second.width != 64 || t->second.is_signed)
            return fail("push constant block is not a struct of u64");
        for (size_t k = 0; k < members_; ++k)
            if (words(s)[2 + k] != u64_) return fail("push constant block is not a struct of u64");
        return check_push_uses() && check_offsets();
    }

    // Growing the struct must not change any other value of that type.
    bool check_push_uses() {
        for (size_t n = 0; n < insts_.size(); ++n) {
            const Inst& i = insts_[n];
            const uint32_t* w = words(i);
            switch (i.op) {
                case kOpTypeStruct:
                case kOpTypeFunction:
                case kOpTypeArray:
                case kOpTypeRuntimeArray:
                    for (size_t k = 2; k < i.wc; ++k) {
                        if (i.op == kOpTypeArray && k == 3) break;  // length
                        if (w[k] == struct_id_ || w[k] == push_ptr_) return fail("push constant type used elsewhere");
                    }
                    break;
                case kOpTypePointer:
                    if (i.wc == 4 && (w[3] == push_ptr_ || (w[3] == struct_id_ && w[1] != push_ptr_)))
                        return fail("push constant type used elsewhere");
                    break;
                // Instructions whose first word is a result type.
                case 1: case 44: case 46: case 51: case 55: case 57: case 61: case 80: case 81: case 82: case 83:
                case 169: case 245: case 400:
                    if (i.wc >= 3 && (w[1] == struct_id_ || w[1] == push_ptr_))
                        return fail("push constant type used elsewhere");
                    break;
                case kOpVariable:
                    if (i.wc >= 4 && w[1] == push_ptr_ && w[2] != push_var_)
                        return fail("push constant type used elsewhere");
                    break;
                default: break;
            }
            if (i.func < 0) continue;
            for (size_t k = 1; k < i.wc; ++k) {
                if (!may_be_id(i.op, k) || w[k] != push_var_) continue;
                if (!((i.op == kOpAccessChain || i.op == kOpInBoundsAccessChain) && k == 3))
                    return fail("push constant block accessed other than by access chain");
            }
        }
        return true;
    }

    bool check_offsets() {
        std::unordered_map<uint32_t, uint32_t> offsets;
        std::unordered_set<uint32_t> readonly;
        for (size_t n = 0; n < insts_.size(); ++n) {
            const Inst& i = insts_[n];
            const uint32_t* w = words(i);
            if (i.op != kOpMemberDecorate || i.wc < 4 || w[1] != struct_id_) continue;
            last_member_decoration_ = n;
            if (w[3] == kDecOffset && i.wc >= 5) offsets[w[2]] = w[4];
            if (w[3] == kDecNonWritable) readonly.insert(w[2]);
        }
        uint64_t end = 0;
        for (uint32_t k = 0; k < members_; ++k) {
            const auto o = offsets.find(k);
            if (o == offsets.end()) return fail("push constant member without Offset");
            end = std::max<uint64_t>(end, uint64_t{o->second} + 8);
        }
        members_readonly_ = readonly.size() == members_;

        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        for (size_t k = 0; k < locations_.size(); ++k)
            ranges.emplace_back(uint64_t{layout_.attr_addr_offset} + 8 * k, 8);
        ranges.emplace_back(layout_.instance_offset, 4);
        ranges.emplace_back(layout_.base_instance_offset, 4);
        for (const auto& [off, size] : ranges)
            if (off % size || off + size > UINT32_MAX) return fail("new push constant offset is misaligned or too large");
        std::sort(ranges.begin(), ranges.end());
        for (const auto& [off, size] : ranges) {
            if (off < end) return fail("new push constant members overlap");
            end = off + size;
        }
        if (members_ + ranges.size() + 2 > 0xffff) return fail("push constant block too large");
        return true;
    }

    // Declarations are reused when the module already has them.
    uint32_t uint_constant(uint32_t value) {
        for (const auto& [id, c] : constants_)
            if (c.type == u32_ && c.value == value) return id;
        return constant(u32_, value);
    }
    uint32_t constant(uint32_t type, uint32_t value) {
        for (const auto& [id, c] : constants_)
            if (c.type == type && c.value == value) return id;
        const uint32_t id = new_id();
        emit(decls_, kOpConstant, {type, id, value});
        constants_[id] = {type, value};
        return id;
    }
    uint32_t pointer(uint32_t storage, uint32_t pointee) {
        for (const auto& [id, p] : pointers_)
            if (p.storage == storage && p.pointee == pointee) return id;
        const uint32_t id = new_id();
        emit(decls_, kOpTypePointer, {id, storage, pointee});
        pointers_[id] = {storage, pointee};
        return id;
    }

    uint32_t load_push(Words& code, uint32_t type, uint32_t member) {
        const uint32_t ptr_type = pointer(kStoragePushConstant, type);
        const uint32_t index = uint_constant(member);
        const uint32_t ptr = new_id(), value = new_id();
        emit(code, kOpAccessChain, {ptr_type, ptr, push_var_, index});
        emit(code, kOpLoad, {type, value, ptr});
        return value;
    }

    void rewrite(Words& out) {
        // u32 has to be declared ahead of the struct that now has members of that type.
        Words u32_decl;
        size_t u32_inst = SIZE_MAX;
        for (size_t n = 0; n < first_function_; ++n) {
            const uint32_t* w = words(insts_[n]);
            if (insts_[n].op == kOpTypeInt && insts_[n].wc == 4 && w[2] == 32 && w[3] == 0) {
                u32_ = w[1];
                u32_inst = n;
                break;
            }
        }
        if (u32_inst == SIZE_MAX) {
            u32_ = new_id();
            ints_[u32_] = {32, 0};
            emit(u32_decl, kOpTypeInt, {u32_, 32, 0});
        } else if (u32_inst > struct_inst_) {
            u32_decl.assign(words(insts_[u32_inst]), words(insts_[u32_inst]) + 4);
            removed_insts_.insert(u32_inst);
        }

        const uint32_t attrs = static_cast<uint32_t>(locations_.size());
        Words code, annotations;
        uint32_t psb_block = 0, psb_block_ptr = 0, psb_uint_ptr = 0, zero = 0;
        std::vector<size_t> order(inputs_.size());
        for (size_t k = 0; k < order.size(); ++k) order[k] = k;
        std::stable_sort(order.begin(), order.end(),
                         [this](size_t a, size_t b) { return inputs_[a].member < inputs_[b].member; });
        for (size_t k : order) {
            Input& in = inputs_[k];
            if (!in.loads) continue;
            const uint32_t member = static_cast<uint32_t>(members_) + static_cast<uint32_t>(in.member);
            uint32_t x;
            if (in.is_attr) {
                if (!psb_block) {
                    psb_block = new_id();
                    emit(decls_, kOpTypeStruct, {psb_block, u32_});
                    emit(annotations, kOpDecorate, {psb_block, kDecBlock});
                    emit(annotations, kOpMemberDecorate, {psb_block, 0, kDecOffset, 0});
                    emit(annotations, kOpMemberDecorate, {psb_block, 0, kDecNonWritable});
                    psb_block_ptr = pointer(kStoragePhysical, psb_block);
                    psb_uint_ptr = pointer(kStoragePhysical, u32_);
                    zero = uint_constant(0);
                }
                const uint32_t address = load_push(code, u64_, member);
                const uint32_t block = new_id(), element = new_id();
                x = new_id();
                emit(code, kOpConvertUToPtr, {psb_block_ptr, block, address});
                emit(code, kOpAccessChain, {psb_uint_ptr, element, block, zero});
                emit(code, kOpLoad, {u32_, x, element, kMemoryAligned, 4});
            } else {
                x = load_push(code, u32_, member);
            }
            if (in.is_signed) {
                const uint32_t cast = new_id();
                emit(code, kOpBitcast, {in.scalar, cast, x});
                x = cast;
            }
            if (in.count > 1) {
                const uint32_t vec = new_id(), z = constant(in.scalar, 0);
                Words parts = {in.type, vec, x};
                for (uint32_t c = 1; c < in.count; ++c) parts.push_back(c == 3 ? constant(in.scalar, 1) : z);
                code.push_back((static_cast<uint32_t>(parts.size() + 1) << 16) | kOpCompositeConstruct);
                code.insert(code.end(), parts.begin(), parts.end());
                x = vec;
            }
            in.value = x;
        }

        Words members;
        for (uint32_t k = 0; k < attrs + 2; ++k) {
            const uint32_t off = k < attrs ? layout_.attr_addr_offset + 8 * k
                                 : k == attrs ? layout_.instance_offset : layout_.base_instance_offset;
            const uint32_t member = static_cast<uint32_t>(members_) + k;
            emit(members, kOpMemberDecorate, {struct_id_, member, kDecOffset, off});
            if (members_readonly_) emit(members, kOpMemberDecorate, {struct_id_, member, kDecNonWritable});
        }

        // Hoisted loads go after the entry block's variables.
        size_t hoist = SIZE_MAX;
        for (size_t n = 0; n < insts_.size(); ++n) {
            if (insts_[n].func != entry_func_ || insts_[n].op != kOpLabel) continue;
            hoist = n + 1;
            for (size_t m = n + 1; m < insts_.size() && insts_[m].func == entry_func_; ++m) {
                if (insts_[m].op == kOpLabel) break;
                if (insts_[m].op == kOpVariable) hoist = m + 1;
            }
            break;
        }

        Words res(in_.begin(), in_.begin() + 5);
        res.reserve(in_.size() + code.size() + annotations.size() + members.size() + decls_.size() + 64);
        for (size_t n = 0; n < insts_.size(); ++n) {
            const Inst& i = insts_[n];
            const uint32_t* w = words(i);
            if (n == first_function_) res.insert(res.end(), decls_.begin(), decls_.end());
            if (n == hoist) res.insert(res.end(), code.begin(), code.end());

            const auto load = loads_.find(n);
            if (load != loads_.end()) {
                const Input& in = inputs_[load->second.input];
                if (load->second.component == UINT32_MAX) emit(res, kOpCopyObject, {w[1], w[2], in.value});
                else emit(res, kOpCompositeExtract, {w[1], w[2], in.value, load->second.component});
            } else if (removed_insts_.count(n)) {
                // access chain into a removed variable, or a moved declaration
            } else if (i.op == kOpVariable && i.wc >= 3 && input_index_.count(w[2])) {
                // removed input
            } else if ((i.op == kOpName || i.op == kOpDecorate || i.op == kOpDecorateId || i.op == kOpDecorateString) &&
                       i.wc >= 2 && (input_index_.count(w[1]) || chains_.count(w[1]))) {
                // names and decorations of removed ids
            } else if (i.op == kOpEntryPoint) {
                size_t k = 3;  // skip the nul terminated name
                while (k < i.wc) {
                    const uint32_t s = w[k++];
                    if (!(s & 0xffu) || !(s & 0xff00u) || !(s & 0xff0000u) || !(s & 0xff000000u)) break;
                }
                const size_t start = res.size();
                res.insert(res.end(), w, w + k);
                for (; k < i.wc; ++k)
                    if (!input_index_.count(w[k])) res.push_back(w[k]);
                res[start] = (static_cast<uint32_t>(res.size() - start) << 16) | kOpEntryPoint;
            } else if (n == struct_inst_) {
                res.insert(res.end(), u32_decl.begin(), u32_decl.end());
                res.push_back((static_cast<uint32_t>(i.wc + attrs + 2) << 16) | kOpTypeStruct);
                res.insert(res.end(), w + 1, w + i.wc);
                res.insert(res.end(), attrs, u64_);
                res.insert(res.end(), 2, u32_);
            } else {
                res.insert(res.end(), w, w + i.wc);
            }

            if (n == last_member_decoration_) {
                res.insert(res.end(), members.begin(), members.end());
                res.insert(res.end(), annotations.begin(), annotations.end());
            }
        }
        res[3] = bound_;
        out = std::move(res);
    }

    const Words& in_;
    const std::vector<uint32_t>& locations_;
    const UniformInstanceLayout layout_;
    const char* why_ = "";

    std::vector<Inst> insts_;
    std::unordered_map<uint32_t, int> functions_;
    std::unordered_map<uint32_t, IntType> ints_;
    std::unordered_map<uint32_t, VecType> vectors_;
    std::unordered_map<uint32_t, PtrType> pointers_;
    std::unordered_map<uint32_t, Constant> constants_;
    std::vector<Input> inputs_;
    std::unordered_map<uint32_t, size_t> input_index_;
    std::unordered_map<uint32_t, Chain> chains_;
    std::unordered_map<size_t, Chain> loads_;  // instruction index -> what it reads
    std::unordered_set<size_t> removed_insts_;
    Words decls_;

    uint32_t bound_ = 0, u32_ = 0, u64_ = 0, push_var_ = 0, push_ptr_ = 0, struct_id_ = 0;
    size_t first_function_ = SIZE_MAX, struct_inst_ = SIZE_MAX, last_member_decoration_ = SIZE_MAX;
    size_t members_ = 0;
    int entry_func_ = -1;
    bool members_readonly_ = false;
};

}  // namespace

bool spirv_make_uniform_instance(const std::vector<uint32_t>& in, const std::vector<uint32_t>& attr_locations,
                                 const UniformInstanceLayout& l, std::vector<uint32_t>& out, std::string& why) {
    try {
        std::vector<uint32_t> result;
        std::string reason;
        const bool ok = Patcher(in, attr_locations, l).run(result, reason);
        out = std::move(result);
        why = std::move(reason);
        return ok;
    } catch (...) {  // allocation failure
        out.clear();
        why.clear();
        return false;
    }
}

}  // namespace machlator::gfx::metal
