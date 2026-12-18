#!/usr/bin/env bash
# Scan or compile-check CUDA sources for sm_61 (Pascal) safety.
# Contract: scripts/check-sm61-ptx.sh <file.cu|dir> [--compile-ptx <file.cu>]
set -euo pipefail

REQUIRED_NVCC="/home/arco/cuda-12.8/bin/nvcc"
NVCC_BIN=""
CHECK_TMPDIR=""
cleanup() {
    if [[ -n "$CHECK_TMPDIR" ]]; then
        rm -rf "$CHECK_TMPDIR"
    fi
}
trap cleanup EXIT

usage() {
    cat <<'EOF'
Usage:
  check-sm61-ptx.sh <file.cu|file.cuh|dir>
      Recursively scan .cu/.cuh files for unguarded Pascal-incompatible
      constructs (cp.async, mma.sync, wmma::, __nv_bfloat16, L2::256B,
      ld.global.nc.L1::no_allocate) and exit non-zero on hits.
  check-sm61-ptx.sh --compile-ptx <file.cu>
      Compile with CUDA 12.8 nvcc -ptx -arch=sm_61 and verify the generated
      PTX contains no .target sm_80, cp.async, or mma.sync.
  check-sm61-ptx.sh --help

Environment:
  NVCC  Optional nvcc override. Must exist and report CUDA release 12.8.
        Defaults to /home/arco/cuda-12.8/bin/nvcc. CUDA 13.x is rejected.
EOF
}

die() {
    printf 'check-sm61-ptx: %s\n' "$*" >&2
    exit 2
}

resolve_nvcc() {
    local candidate="${NVCC:-$REQUIRED_NVCC}"
    if [[ "$candidate" != */* ]]; then
        local found
        found="$(command -v "$candidate" 2>/dev/null || true)"
        if [[ -n "$found" ]]; then
            candidate="$found"
        fi
    fi
    if [[ ! -x "$candidate" ]]; then
        die "nvcc not executable: $candidate (required: $REQUIRED_NVCC)"
    fi
    local version
    if ! version="$("$candidate" --version 2>&1)"; then
        die "failed to run nvcc --version: $candidate"
    fi
    if [[ "$version" != *"release 12.8"* ]]; then
        local first_line
        first_line="$(printf '%s\n' "$version" | head -n 1)"
        die "CUDA 12.8 required (got '$first_line' from $candidate); refusing CUDA 13.x/other"
    fi
    NVCC_BIN="$candidate"
}

scan_target() {
    local target="$1"
    local files=()
    if [[ -f "$target" ]]; then
        files=("$target")
    elif [[ -d "$target" ]]; then
        while IFS= read -r -d '' f; do
            files+=("$f")
        done < <(find "$target" -type f \( -name '*.cu' -o -name '*.cuh' \) -print0 | sort -z)
        if [[ ${#files[@]} -eq 0 ]]; then
            die "no .cu/.cuh files found under directory: $target"
        fi
    else
        die "path not found: $target"
    fi

    python3 - "${files[@]}" <<'PY'
import re
import sys

PATTERNS = [
    ("cp.async", re.compile(r"cp\.async")),
    ("mma.sync", re.compile(r"mma\.sync")),
    ("wmma::", re.compile(r"wmma::")),
    ("__nv_bfloat16", re.compile(r"__nv_bfloat16")),
    ("L2::256B", re.compile(r"L2::256B")),
    ("ld.global.nc.L1::no_allocate", re.compile(r"ld\.global\.nc\.L1::no_allocate")),
]

ARCH = 610  # sm_61


def strip_comments_and_strings(text, keep_strings):
    out = []
    i = 0
    n = len(text)
    state = "code"
    while i < n:
        c = text[i]
        if state == "code":
            if c == "/" and i + 1 < n and text[i + 1] == "/":
                out.append("  ")
                i += 2
                state = "line_comment"
                continue
            if c == "/" and i + 1 < n and text[i + 1] == "*":
                out.append("  ")
                i += 2
                state = "block_comment"
                continue
            if c == '"':
                out.append(c if keep_strings else " ")
                i += 1
                state = "string"
                continue
            if c == "'":
                out.append(c if keep_strings else " ")
                i += 1
                state = "char"
                continue
            out.append(c)
            i += 1
            continue
        if state == "line_comment":
            if c == "\n":
                out.append("\n")
                state = "code"
            else:
                out.append(" ")
            i += 1
            continue
        if state == "block_comment":
            if c == "*" and i + 1 < n and text[i + 1] == "/":
                out.append("  ")
                i += 2
                state = "code"
                continue
            out.append("\n" if c == "\n" else " ")
            i += 1
            continue
        # string or char literal
        quote = '"' if state == "string" else "'"
        if c == "\\" and i + 1 < n:
            if keep_strings:
                out.append(c)
                out.append(text[i + 1])
            else:
                out.append("  ")
            i += 2
            continue
        if c == quote:
            out.append(c if keep_strings else " ")
            i += 1
            state = "code"
            continue
        if c == "\n":
            out.append("\n")
            i += 1
            state = "code"
            continue
        out.append(c if keep_strings else " ")
        i += 1
    return "".join(out)


TOKEN_RE = re.compile(
    r"\s*(?:(&&|\|\||==|!=|>=|<=|>|<|!|\(|\))|"
    r"([A-Za-z_][A-Za-z0-9_]*)|"
    r"(0[xX][0-9A-Fa-f]+[uUlL]*|[0-9]+[uUlL]*))"
)


def tokenize(cond):
    tokens = []
    i = 0
    n = len(cond)
    while i < n:
        if cond[i].isspace():
            i += 1
            continue
        m = TOKEN_RE.match(cond, i)
        if not m:
            return None
        if m.group(1) is not None:
            tokens.append(("op", m.group(1)))
        elif m.group(2) is not None:
            tokens.append(("id", m.group(2)))
        else:
            tokens.append(("num", m.group(3)))
        i = m.end()
    return tokens


def truth(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    return v != 0


def as_num(v):
    if v is None or isinstance(v, bool):
        return None
    return v


def t_not(v):
    tv = truth(v)
    return None if tv is None else (not tv)


def t_and(a, b):
    ta, tb = truth(a), truth(b)
    if ta is False or tb is False:
        return False
    if ta is True and tb is True:
        return True
    return None


def t_or(a, b):
    ta, tb = truth(a), truth(b)
    if ta is True or tb is True:
        return True
    if ta is False and tb is False:
        return False
    return None


def parse_cond_value(tokens):
    """Return (value, next_index) or (None, next_index) on unknown/parse failure."""
    pos = [0]

    def peek():
        return tokens[pos[0]] if pos[0] < len(tokens) else None

    def take():
        tok = peek()
        if tok is not None:
            pos[0] += 1
        return tok

    def parse_or():
        left = parse_and()
        while peek() == ("op", "||"):
            take()
            right = parse_and()
            left = t_or(left, right)
        return left

    def parse_and():
        left = parse_unary()
        while peek() == ("op", "&&"):
            take()
            right = parse_unary()
            left = t_and(left, right)
        return left

    def parse_unary():
        if peek() == ("op", "!"):
            take()
            return t_not(parse_unary())
        return parse_cmp()

    def parse_cmp():
        left = parse_primary()
        tok = peek()
        if tok is not None and tok[0] == "op" and tok[1] in ("==", "!=", ">=", "<=", ">", "<"):
            op = take()[1]
            right = parse_primary()
            if isinstance(left, bool) or isinstance(right, bool):
                return None
            ln, rn = as_num(left), as_num(right)
            if ln is None or rn is None:
                return None
            if op == "==":
                return ln == rn
            if op == "!=":
                return ln != rn
            if op == ">=":
                return ln >= rn
            if op == "<=":
                return ln <= rn
            if op == ">":
                return ln > rn
            return ln < rn
        return left

    def parse_primary():
        tok = take()
        if tok is None:
            return None
        kind, val = tok
        if kind == "op" and val == "(":
            inner = parse_or()
            if peek() == ("op", ")"):
                take()
                return inner
            return None
        if kind == "op":
            return None
        if kind == "num":
            raw = val.rstrip("uUlL")
            try:
                return int(raw, 0) if not (len(raw) > 1 and raw.startswith("0") and raw[1] in "0123456789") else int(raw, 10)
            except ValueError:
                return None
        # identifier
        if val == "defined":
            paren = False
            if peek() == ("op", "("):
                take()
                paren = True
            name_tok = take()
            if name_tok is None or name_tok[0] != "id":
                return None
            if paren:
                if peek() != ("op", ")"):
                    return None
                take()
            return True if name_tok[1] == "__CUDA_ARCH__" else None
        if val == "__CUDA_ARCH__":
            return ARCH
        return None

    result = parse_or()
    if pos[0] != len(tokens):
        return None
    return result


def eval_cond(cond):
    tokens = tokenize(cond)
    if tokens is None:
        return None
    if not tokens:
        return None
    return parse_cond_value(tokens)


def scan_file(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read()
    clean = strip_comments_and_strings(raw, keep_strings=True)
    clean_nostr = strip_comments_and_strings(raw, keep_strings=False)
    raw_lines = raw.splitlines()
    clean_lines = clean.splitlines()
    clean_nostr_lines = clean_nostr.splitlines()
    stack = []
    hits = []
    asm_ctx = False

    def current_safe():
        return bool(stack) and stack[-1]["safe"]

    for idx, clean_line in enumerate(clean_lines):
        lineno = idx + 1
        raw_line = raw_lines[idx] if idx < len(raw_lines) else ""
        nostr_line = clean_nostr_lines[idx] if idx < len(clean_nostr_lines) else ""
        stripped = clean_line.lstrip()
        if re.search(r"\b(?:asm|__asm__)\b", clean_line):
            asm_ctx = True
        m = re.match(r"#\s*([A-Za-z_]+)\b(.*)", stripped)
        if m:
            directive = m.group(1)
            rest = m.group(2).strip()
            if directive == "if":
                parent_safe = current_safe()
                condv = eval_cond(rest)
                branch = condv
                frame = {
                    "parent_safe": parent_safe,
                    "prior": condv,
                    "safe": parent_safe or (truth(branch) is False),
                }
                stack.append(frame)
                continue
            if directive == "ifdef":
                parent_safe = current_safe()
                words = rest.split()
                condv = True if (words and words[0] == "__CUDA_ARCH__") else None
                frame = {
                    "parent_safe": parent_safe,
                    "prior": condv,
                    "safe": parent_safe or (truth(condv) is False),
                }
                stack.append(frame)
                continue
            if directive == "ifndef":
                parent_safe = current_safe()
                words = rest.split()
                condv = False if (words and words[0] == "__CUDA_ARCH__") else None
                frame = {
                    "parent_safe": parent_safe,
                    "prior": condv,
                    "safe": parent_safe or (truth(condv) is False),
                }
                stack.append(frame)
                continue
            if directive == "elif":
                if stack:
                    frame = stack[-1]
                    condv = eval_cond(rest)
                    branch = t_and(condv, t_not(frame["prior"]))
                    frame["prior"] = t_or(frame["prior"], condv)
                    frame["safe"] = frame["parent_safe"] or (truth(branch) is False)
                continue
            if directive == "else":
                if stack:
                    frame = stack[-1]
                    branch = t_not(frame["prior"])
                    frame["prior"] = True
                    frame["safe"] = frame["parent_safe"] or (truth(branch) is False)
                continue
            if directive == "endif":
                if stack:
                    stack.pop()
                continue

        if current_safe():
            if asm_ctx and ";" in nostr_line:
                asm_ctx = False
            continue
        # Inline PTX lives in asm string literals (possibly multi-line); ordinary strings are blanked.
        scan_line = clean_line if asm_ctx else nostr_line
        for name, rx in PATTERNS:
            if rx.search(scan_line):
                hits.append((path, lineno, name, raw_line.strip()))
        if asm_ctx and ";" in nostr_line:
            asm_ctx = False
    return hits


def main():
    paths = sys.argv[1:]
    all_hits = []
    for path in paths:
        all_hits.extend(scan_file(path))
    if all_hits:
        for path, lineno, name, text in all_hits:
            print(f"{path}:{lineno}: {name}: {text}", file=sys.stderr)
        print(f"check-sm61-ptx: {len(all_hits)} unguarded construct(s) in {len(paths)} file(s)", file=sys.stderr)
        return 1
    print(f"check-sm61-ptx: scanned {len(paths)} file(s), no unguarded Pascal-incompatible constructs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
PY
}

compile_ptx() {
    local file="$1"
    local tmpdir
    tmpdir="$(mktemp -d /tmp/check-sm61-ptx.XXXXXX)"
    CHECK_TMPDIR="$tmpdir"
    local ptx="$tmpdir/out.ptx"
    local nvcc_log="$tmpdir/nvcc.log"

    local host_flags=()
    local conda_cxx="${HOME:-/home/arco}/.conda/envs/sdbuild/bin/x86_64-conda-linux-gnu-g++"
    if [[ -x "$conda_cxx" ]]; then
        host_flags=(-ccbin "$conda_cxx")
    else
        host_flags=(-allow-unsupported-compiler)
    fi
    if ! "$NVCC_BIN" -ptx -arch=sm_61 "${host_flags[@]}" -o "$ptx" "$file" >"$nvcc_log" 2>&1; then
        cat "$nvcc_log" >&2
        printf 'check-sm61-ptx: nvcc -ptx -arch=sm_61 failed for %s\n' "$file" >&2
        exit 1
    fi
    if [[ ! -s "$ptx" ]]; then
        die "nvcc produced no PTX output for: $file"
    fi

    local forbidden=0
    if grep -En '\.target[[:space:]]+sm_80([^0-9]|$)' "$ptx" >&2; then
        forbidden=1
    fi
    if grep -En 'cp\.async' "$ptx" >&2; then
        forbidden=1
    fi
    if grep -En 'mma\.sync' "$ptx" >&2; then
        forbidden=1
    fi
    if [[ "$forbidden" -ne 0 ]]; then
        printf 'check-sm61-ptx: forbidden sm_80+/Tensor constructs found in PTX for %s\n' "$file" >&2
        exit 1
    fi
    printf 'check-sm61-ptx: compiled %s to sm_61 PTX with no forbidden constructs\n' "$file"
}

if [[ $# -eq 0 ]]; then
    usage >&2
    exit 2
fi

case "$1" in
    -h|--help)
        usage
        exit 0
        ;;
    --compile-ptx)
        if [[ $# -ne 2 ]]; then
            die "usage: check-sm61-ptx.sh --compile-ptx <file.cu>"
        fi
        if [[ ! -f "$2" ]]; then
            die "file not found: $2"
        fi
        resolve_nvcc
        compile_ptx "$2"
        ;;
    -*)
        die "unknown option: $1 (try --help)"
        ;;
    *)
        if [[ $# -ne 1 ]]; then
            die "usage: check-sm61-ptx.sh <file.cu|dir> or --compile-ptx <file.cu>"
        fi
        resolve_nvcc
        scan_target "$1"
        ;;
esac
