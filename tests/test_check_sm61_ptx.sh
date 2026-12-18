#!/usr/bin/env bash
# Tests for scripts/check-sm61-ptx.sh (CPU-only; uses nvcc 12.8 PTX compile).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CHECK="$SCRIPT_DIR/scripts/check-sm61-ptx.sh"

WORK="$(mktemp -d /tmp/check-sm61-test-XXXXXX)"
trap 'rm -rf "$WORK"' EXIT

PASS=0
FAIL=0
FAILED_NAMES=()

ok() {
    local name="$1"
    PASS=$((PASS + 1))
    printf 'PASS: %s\n' "$name"
}

bad() {
    local name="$1"
    local detail="${2:-}"
    FAIL=$((FAIL + 1))
    FAILED_NAMES+=("$name")
    printf 'FAIL: %s%s\n' "$name" "${detail:+ ($detail)}" >&2
}

run_expect() {
    local name="$1"
    local expected="$2" # zero|nonzero
    shift 2
    local out rc
    set +e
    out="$("$@" 2>&1)"
    rc=$?
    set -e
    if [[ "$expected" == "zero" && "$rc" -eq 0 ]]; then
        ok "$name"
    elif [[ "$expected" == "nonzero" && "$rc" -ne 0 ]]; then
        ok "$name"
    else
        bad "$name" "exit=$rc; output=$(printf '%s' "$out" | head -n 3)"
    fi
}

run_expect_contains() {
    local name="$1"
    local expected="$2"
    local needle="$3"
    shift 3
    local out rc
    set +e
    out="$("$@" 2>&1)"
    rc=$?
    set -e
    if [[ "$expected" == "zero" && "$rc" -ne 0 ]]; then
        bad "$name" "exit=$rc; output=$(printf '%s' "$out" | head -n 3)"
    elif [[ "$expected" == "nonzero" && "$rc" -eq 0 ]]; then
        bad "$name" "expected nonzero exit; output=$(printf '%s' "$out" | head -n 3)"
    elif [[ "$out" != *"$needle"* ]]; then
        bad "$name" "missing '$needle' in output"
    else
        ok "$name"
    fi
}

# (f) Script hardcodes/verifies CUDA 12.8 path.
if grep -q '/home/arco/cuda-12.8/bin/nvcc' "$CHECK"; then
    ok "script references /home/arco/cuda-12.8/bin/nvcc"
else
    bad "script references /home/arco/cuda-12.8/bin/nvcc"
fi

# (a) Guarded sm_80 constructs pass.
cat >"$WORK/guarded.cu" <<'CU'
#if __CUDA_ARCH__ >= 800
__device__ void guarded_sm80() {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(0), "r"(0));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};");
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> f;
    __nv_bfloat16 x;
    const int l2 = L2::256B;
    asm volatile("ld.global.nc.L1::no_allocate.f32 %0, [%1];" : "=f"(x) : "l"(0));
    (void)f; (void)l2;
}
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ void guarded_sm100() { asm volatile("cp.async"); }
#else
__device__ void guarded_other() { float f = 1.0f; (void)f; }
#endif
CU
run_expect_contains "guarded sm_80 constructs pass" zero "no unguarded" \
    "$CHECK" "$WORK/guarded.cu"

# (b) Each contract pattern is caught when unguarded.
declare -A PATTERNS=(
    [cp.async]='asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(0), "r"(0));'
    [mma.sync]='asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};");'
    [wmma::]='nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> f;'
    [__nv_bfloat16]='__nv_bfloat16 x;'
    [L2::256B]='const int l2 = L2::256B;'
    [ld.global.nc.L1::no_allocate]='asm volatile("ld.global.nc.L1::no_allocate.f32 %0, [%1];" : "=f"(x) : "l"(0));'
)
for name in "${!PATTERNS[@]}"; do
    safe_name="${name//[^A-Za-z0-9_]/_}"
    cat >"$WORK/unguarded_${safe_name}.cu" <<CU
__device__ void unguarded() {
    ${PATTERNS[$name]}
}
CU
    run_expect_contains "unguarded $name fails" nonzero "$name" \
        "$CHECK" "$WORK/unguarded_${safe_name}.cu"
done

# (c) Unguarded __nv_bfloat16 fails; guarded >=800 passes; #else branch is not guarded.
cat >"$WORK/bf16_bad.cu" <<'CU'
__device__ void bf16_bad(__nv_bfloat16* p) { *p = __nv_bfloat16(0.0f); }
CU
run_expect_contains "unguarded __nv_bfloat16 fails" nonzero "__nv_bfloat16" \
    "$CHECK" "$WORK/bf16_bad.cu"
cat >"$WORK/bf16_guarded.cu" <<'CU'
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ void bf16_ok(__nv_bfloat16* p) { *p = __nv_bfloat16(0.0f); }
#endif
CU
run_expect_contains "guarded __nv_bfloat16 passes" zero "no unguarded" \
    "$CHECK" "$WORK/bf16_guarded.cu"
cat >"$WORK/else_branch.cu" <<'CU'
#if __CUDA_ARCH__ >= 800
__device__ void ok() {}
#else
__device__ void bad() { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(0), "r"(0)); }
#endif
CU
run_expect_contains "#else branch construct is unguarded" nonzero "cp.async" \
    "$CHECK" "$WORK/else_branch.cu"
cat >"$WORK/inverse_guard.cu" <<'CU'
#if __CUDA_ARCH__ < 800
__device__ void sm61() {}
#else
__device__ void safe_fallback() { asm volatile("cp.async"); }
#endif
CU
run_expect_contains "inverse guard #else is protected" zero "no unguarded" \
    "$CHECK" "$WORK/inverse_guard.cu"

# (d) Pattern text in comments/ordinary strings is ignored; inline asm strings still count; directory scan works.
cat >"$WORK/comments.cu" <<'CU'
// cp.async mma.sync wmma:: __nv_bfloat16 L2::256B ld.global.nc.L1::no_allocate
/* mma.sync
   cp.async */
static_assert(1, "cp.async mma.sync wmma::");
const char* s = "wmma:: __nv_bfloat16 cp.async";
CU
run_expect_contains "comment patterns ignored" zero "no unguarded" \
    "$CHECK" "$WORK/comments.cu"
mkdir -p "$WORK/dir/sub"
cp "$WORK/guarded.cu" "$WORK/dir/ok.cu"
cp "$WORK/comments.cu" "$WORK/dir/sub/ok.cuh"
run_expect_contains "directory scan passes clean tree" zero "scanned 2 file(s)" \
    "$CHECK" "$WORK/dir"
cp "$WORK/bf16_bad.cu" "$WORK/dir/sub/bad.cuh"
run_expect_contains "directory scan finds bad nested file" nonzero "bad.cuh" \
    "$CHECK" "$WORK/dir"
mkdir -p "$WORK/emptydir"
run_expect "empty directory fails" nonzero "$CHECK" "$WORK/emptydir"

# (e) --compile-ptx on a tiny valid kernel with nvcc 12.8 sm_61.
cat >"$WORK/ok.cu" <<'CU'
__global__ void add_one(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += 1.0f;
}
CU
run_expect_contains "--compile-ptx valid kernel succeeds" zero "no forbidden constructs" \
    "$CHECK" --compile-ptx "$WORK/ok.cu"

cat >"$WORK/bad_ptx.cu" <<'CU'
__global__ void bad_wmma(float* x) {
#if __CUDA_ARCH__ >= 800
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> f;
    (void)f;
#endif
    x[0] = 1.0f;
}
CU
# Source compiles for sm_61 because body is guarded; guard is compiled out.
run_expect_contains "--compile-ptx accepts guarded sm80 source" zero "no forbidden constructs" \
    "$CHECK" --compile-ptx "$WORK/bad_ptx.cu"

cat >"$WORK/compile_fail.cu" <<'CU'
#error intentional compile failure
CU
run_expect "--compile-ptx compile failure exits nonzero" nonzero \
    "$CHECK" --compile-ptx "$WORK/compile_fail.cu"

# (f) CUDA path/version guard: reject CUDA 13-style override and missing binary.
cat >"$WORK/fake-nvcc-13" <<'SH'
#!/usr/bin/env bash
echo "Cuda compilation tools, release 13.1, V13.1.115"
SH
chmod +x "$WORK/fake-nvcc-13"
run_expect_contains "NVCC override reporting CUDA 13.1 rejected" nonzero "12.8" \
    env NVCC="$WORK/fake-nvcc-13" "$CHECK" "$WORK/guarded.cu"
run_expect "missing NVCC override rejected" nonzero \
    env NVCC="$WORK/no-such-nvcc" "$CHECK" "$WORK/guarded.cu"
if [[ -x /opt/cuda/bin/nvcc ]]; then
    run_expect_contains "/opt/cuda nvcc rejected" nonzero "12.8" \
        env NVCC=/opt/cuda/bin/nvcc "$CHECK" "$WORK/guarded.cu"
fi

run_expect "--help exits 0" zero "$CHECK" --help
run_expect "missing args exits nonzero" nonzero "$CHECK"
run_expect "missing target exits nonzero" nonzero "$CHECK" "$WORK/nope.cu"

printf '\nSummary: PASS=%d FAIL=%d\n' "$PASS" "$FAIL"
if [[ "$FAIL" -ne 0 ]]; then
    if [[ ${#FAILED_NAMES[@]} -gt 0 ]]; then
        printf 'Failed: %s\n' "${FAILED_NAMES[*]}" >&2
    fi
    exit 1
fi
