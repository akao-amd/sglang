"""BRIEF v1 + Amendment1: whole pinned B12 methods with two private hook calls.

The methods execute on private fixture pools, never a serving pool. Removing
the two calls restores the complete B12 reload AST. No production patching.
"""

import ast
import copy
import hashlib
from pathlib import Path
from types import MethodType, SimpleNamespace as NS

SGROOT = Path(__file__).resolve().parents[6]
STOCK_PATH = SGROOT / "python/sglang/srt/mem_cache/memory_pool.py"
STOCK_SHA = "4e21fa5fd06be889748476d70d39e94ee4adf2cac8e8bf3907aae635b3ca3c75"
PLATFORM_HASHES = {
    "cuda.py": "95947d4fc4443772fbe3772df9ba1f3cdbc52c550159009d651ca28c510612e8",
    "rocm.py": "9d776e99fa236f8599502d8f9f6f7f53f117b09486db086d7a4b656a295ec704",
}


def platform(torch, device):
    sources = {}
    for name, digest in PLATFORM_HASHES.items():
        raw = (SGROOT / "python/sglang/srt/platforms" / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest
        sources[name] = ast.parse(raw)
    mixin = next(
        node
        for node in sources["rocm.py"].body
        if isinstance(node, ast.ClassDef) and node.name == "RocmDeviceMixin"
    )
    assert [ast.unparse(node) for node in mixin.bases] == ["CudaDeviceMixin"]
    assert not any(
        isinstance(node, ast.FunctionDef) and node.name == "synchronize"
        for node in mixin.body
    )
    cuda = next(
        node
        for node in sources["cuda.py"].body
        if isinstance(node, ast.ClassDef) and node.name == "CudaDeviceMixin"
    )
    sync = copy.deepcopy(
        next(
            node
            for node in cuda.body
            if isinstance(node, ast.FunctionDef) and node.name == "synchronize"
        )
    )
    assert ast.dump(ast.Module(body=sync.body, type_ignores=[])) == ast.dump(
        ast.parse("torch.cuda.synchronize()")
    )
    namespace = dict(torch=torch)
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[sync], type_ignores=[])),
            "<pinned platform synchronize>",
            "exec",
        ),
        namespace,
    )
    result = NS()
    result.synchronize = (
        MethodType(namespace["synchronize"], result)
        if device == "cuda"
        else lambda: None
    )
    return result


def methods(platform, invalidate, publish):
    raw = STOCK_PATH.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == STOCK_SHA
    cls = next(
        node
        for node in ast.parse(raw).body
        if isinstance(node, ast.ClassDef) and node.name == "MHATokenToKVPool"
    )
    baseline = {
        node.name: copy.deepcopy(node)
        for node in cls.body
        if isinstance(node, ast.FunctionDef)
        and node.name in ("get_cpu_copy", "load_cpu_copy")
    }
    original = baseline["load_cpu_copy"]
    modified = copy.deepcopy(original)
    modified.name = "load_cpu_copy_certificate"
    sync = [
        i
        for i, node in enumerate(modified.body)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "current_platform.synchronize"
    ]
    assert len(sync) == 2
    modified.body.insert(
        sync[-1] + 1, ast.parse("_publish_reload(self, indices)").body[0]
    )
    modified.body.insert(
        sync[0] + 1, ast.parse("_invalidate_reload(self, indices)").body[0]
    )
    restored = copy.deepcopy(modified)
    restored.name = original.name
    restored.body = [
        node
        for node in restored.body
        if not (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func)
            in ("_invalidate_reload", "_publish_reload")
        )
    ]
    assert ast.dump(restored) == ast.dump(original)
    namespace = dict(
        current_platform=platform,
        _invalidate_reload=invalidate,
        _publish_reload=publish,
    )
    tree = ast.fix_missing_locations(
        ast.Module(body=list(baseline.values()) + [modified], type_ignores=[])
    )
    exec(compile(tree, str(STOCK_PATH), "exec"), namespace)
    return namespace, ast.unparse(tree)
