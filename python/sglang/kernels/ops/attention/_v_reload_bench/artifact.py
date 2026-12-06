"""BRIEF v1 + Amendment1: content-addressed private reload artifacts."""

import hashlib
import json
import re

import torch


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def raw_bytes(tensor):
    return tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()


def retain(root, raw):
    digest = sha(raw)
    path = root / "bytes" / (digest + ".bin")
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        assert path.read_bytes() == raw
    else:
        path.write_bytes(raw)
    return dict(sha256=digest, size=len(raw))


def native(compiled, root, context):
    payloads = {
        key: compiled.asm[key].encode() for key in ("ttir", "ttgir", "llir", "amdgcn")
    }
    payloads["hsaco"] = compiled.asm["hsaco"]
    metadata = {
        key: getattr(compiled.metadata, key)
        for key in (
            "name",
            "arch",
            "backend_name",
            "triton_version",
            "warp_size",
            "num_warps",
            "num_ctas",
            "num_stages",
            "shared",
            "global_scratch_size",
        )
    }
    payloads["metadata.json"] = json.dumps(metadata, sort_keys=True).encode()
    hashes = {key: sha(value) for key, value in payloads.items()}
    bundle = sha(json.dumps(hashes, sort_keys=True).encode())
    directory = root / "native" / bundle
    directory.mkdir(parents=True, exist_ok=True)
    for key, value in payloads.items():
        path = directory / (compiled.metadata.name + "." + key)
        if path.exists():
            assert path.read_bytes() == value
        else:
            path.write_bytes(value)
    assembly = payloads["amdgcn"].decode()
    resources = {
        key: int(re.search("\\." + key + ":\\s*(\\d+)", assembly)[1])
        for key in ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count")
    }
    resources.update(
        shared=compiled.metadata.shared,
        scratch=compiled.metadata.global_scratch_size,
        private=int(
            re.search("\\.amdhsa_private_segment_fixed_size\\s+(\\d+)", assembly)[1]
        ),
    )
    atomic_ops = re.findall("^\\s+(\\w*atomic\\w*)\\b", assembly, re.M)
    assert all(("b64" in op for op in atomic_ops))
    assert (
        resources["private"]
        == resources["scratch"]
        == resources["vgpr_spill_count"]
        == 0
    )
    return dict(
        bundle=bundle,
        name=compiled.metadata.name,
        payload_sha256=hashes,
        context=context,
        resources=resources,
        atomic_ops=atomic_ops,
    )
