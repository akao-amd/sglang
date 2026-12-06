"""BRIEF v1 + Amendment1: exact B12 writer bodies plus finite-code metadata."""

import triton
import triton.language as tl
from sglang.kernels.ops.attention.fused_qk_rope_reshape_and_cache import (
    _unit_rope,
    _load_cos_sin,
    _to_q_out,
)


@triton.jit
def _fused_qk_rope_reshape_and_cache_kernel_certificate(
    q_ptr,
    k_ptr,
    v_ptr,
    pos_ptr,
    cos_sin_ptr,
    offs_ptr,
    key_cache_ptr,
    value_cache_ptr,
    slot_mapping_ptr,
    swa_slot_mapping_ptr,
    q_out_ptr,
    k_out_ptr,
    zeros_out_ptr,
    T,
    T_slot,
    q_stride_t,
    q_stride_h,
    q_stride_d,
    k_stride_t,
    k_stride_h,
    k_stride_d,
    v_stride_t,
    v_stride_h,
    v_stride_d,
    cos_sin_stride_t,
    cos_sin_stride_d,
    q_out_stride_t,
    q_out_stride_h,
    q_out_stride_d,
    k_out_stride_t,
    k_out_stride_h,
    k_out_stride_d,
    key_cache_stride_t,
    key_cache_stride_h,
    key_cache_stride_d,
    key_cache_stride_b,
    key_cache_stride_x,
    value_cache_stride_t,
    value_cache_stride_h,
    value_cache_stride_d,
    value_cache_stride_b,
    value_cache_stride_slot_chunk,
    value_cache_stride_x,
    zeros_out_stride_t,
    zeros_out_stride_h,
    zeros_out_stride_d,
    k_scale_ptr,
    v_scale_ptr,
    certificate_words_ptr,
    certificate_enabled_ptr,
    QH_PER_KH: tl.constexpr,
    QH: tl.constexpr,
    KH: tl.constexpr,
    REUSE_FREQS_FRONT_PART: tl.constexpr,
    IS_NEOX: tl.constexpr,
    BLOCK_D_pe: tl.constexpr,
    BLOCK_D_HALF_pe: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    X_SIZE: tl.constexpr,
    FLASH_LAYOUT: tl.constexpr,
    VALUE_SHUFFLE_LAYOUT: tl.constexpr = False,
    HAVE_POS: tl.constexpr = False,
    HAVE_K_SCALE: tl.constexpr = False,
    HAVE_V_SCALE: tl.constexpr = False,
    HAVE_ZEROS: tl.constexpr = False,
    HAS_SWA: tl.constexpr = False,
    CERTIFY: tl.constexpr = False,
    CERT_CAPACITY: tl.constexpr = 0,
    CERT_ORDERED: tl.constexpr = True,
):
    tl.assume(q_stride_t >= 0)
    tl.assume(q_stride_h >= 0)
    tl.assume(q_stride_d >= 0)
    tl.assume(k_stride_t >= 0)
    tl.assume(k_stride_h >= 0)
    tl.assume(k_stride_d >= 0)
    tl.assume(v_stride_t >= 0)
    tl.assume(v_stride_h >= 0)
    tl.assume(v_stride_d >= 0)
    tl.assume(cos_sin_stride_t >= 0)
    tl.assume(cos_sin_stride_d >= 0)
    tl.assume(q_out_stride_t >= 0)
    tl.assume(q_out_stride_h >= 0)
    tl.assume(q_out_stride_d >= 0)
    tl.assume(k_out_stride_t >= 0)
    tl.assume(k_out_stride_h >= 0)
    tl.assume(k_out_stride_d >= 0)
    tl.assume(key_cache_stride_t >= 0)
    tl.assume(key_cache_stride_h >= 0)
    tl.assume(key_cache_stride_d >= 0)
    tl.assume(key_cache_stride_b >= 0)
    tl.assume(key_cache_stride_x >= 0)
    tl.assume(value_cache_stride_t >= 0)
    tl.assume(value_cache_stride_h >= 0)
    tl.assume(value_cache_stride_d >= 0)
    tl.assume(value_cache_stride_b >= 0)
    tl.assume(value_cache_stride_slot_chunk >= 0)
    tl.assume(value_cache_stride_x >= 0)
    tl.assume(zeros_out_stride_t >= 0)
    tl.assume(zeros_out_stride_h >= 0)
    tl.assume(zeros_out_stride_d >= 0)
    pid = tl.program_id(0)
    tl.assume(pid >= 0)
    d_pe_offs = tl.arange(0, BLOCK_D_pe).to(tl.int64)
    if pid < T * QH:
        pid_t = pid // QH
        pid_hq = pid % QH
        if REUSE_FREQS_FRONT_PART:
            if IS_NEOX:
                d_cos_offs = d_pe_offs
                d_cos_offs = tl.where(
                    (d_cos_offs >= BLOCK_D_HALF_pe) & (d_cos_offs < BLOCK_D_pe),
                    d_cos_offs - BLOCK_D_HALF_pe,
                    d_cos_offs,
                ).to(d_cos_offs.dtype)
            else:
                d_cos_offs = d_pe_offs // 2
        else:
            d_cos_offs = d_pe_offs
        pos = tl.load(pos_ptr + pid_t)
        if HAVE_POS:
            offset = tl.load(offs_ptr + pid_t)
            pos = pos + offset
        freq_dim = BLOCK_D_HALF_pe if REUSE_FREQS_FRONT_PART else BLOCK_D_pe
        cos, sin = _load_cos_sin(
            cos_sin_ptr, pos, d_cos_offs, cos_sin_stride_t, cos_sin_stride_d, freq_dim
        )
        q_ptrs = (
            q_ptr + pid_t * q_stride_t + pid_hq * q_stride_h + d_pe_offs * q_stride_d
        )
        q_pe = _unit_rope(
            q_ptrs, cos, sin, d_pe_offs, IS_NEOX, BLOCK_D_pe, BLOCK_D_HALF_pe
        )
        q_out_ptrs = (
            q_out_ptr
            + pid_t * q_out_stride_t
            + pid_hq * q_out_stride_h
            + d_pe_offs * q_out_stride_d
        )
        tl.store(q_out_ptrs, _to_q_out(q_pe, q_out_ptr.dtype.element_ty))
        if HAVE_ZEROS:
            z = tl.zeros((BLOCK_D_pe,), dtype=zeros_out_ptr.dtype.element_ty)
            zeros_out_ptrs = (
                zeros_out_ptr
                + pid_t * zeros_out_stride_t
                + pid_hq * zeros_out_stride_h
                + d_pe_offs * zeros_out_stride_d
            )
            tl.store(zeros_out_ptrs, z)
        if pid_hq % QH_PER_KH == 0:
            pid_slot = tl.load(slot_mapping_ptr + pid_t).to(tl.int64)
            if HAS_SWA:
                pid_slot = tl.load(swa_slot_mapping_ptr + pid_slot)
            if pid_slot >= 0:
                pid_t_slot = pid_slot // BLOCK_SIZE
                pid_b = pid_slot % BLOCK_SIZE
                pid_hk = pid_hq // QH_PER_KH
                if HAVE_K_SCALE:
                    k_scale = tl.load(k_scale_ptr)
                else:
                    k_scale = 1
                k_ptrs = (
                    k_ptr
                    + pid_t * k_stride_t
                    + pid_hk * k_stride_h
                    + d_pe_offs * k_stride_d
                )
                k_pe = _unit_rope(
                    k_ptrs, cos, sin, d_pe_offs, IS_NEOX, BLOCK_D_pe, BLOCK_D_HALF_pe
                )
                k_out_ptrs = (
                    k_out_ptr
                    + pid_t * k_out_stride_t
                    + pid_hk * k_out_stride_h
                    + d_pe_offs * k_out_stride_d
                )
                tl.store(k_out_ptrs, k_pe.to(k_out_ptr.dtype.element_ty))
                k_scale_rcprl = 1 / k_scale
                k_pe = k_pe * k_scale_rcprl
                if FLASH_LAYOUT:
                    k_out_ptrs = (
                        key_cache_ptr
                        + pid_t_slot * key_cache_stride_t
                        + pid_b * key_cache_stride_b
                        + pid_hk * key_cache_stride_h
                        + d_pe_offs * key_cache_stride_d
                    )
                else:
                    k_pe = tl.reshape(k_pe, (BLOCK_D_pe // X_SIZE, X_SIZE))
                    dx_offs = tl.arange(0, BLOCK_D_pe // X_SIZE).to(tl.int64)
                    x_offs = tl.arange(0, X_SIZE).to(tl.int64)
                    k_out_ptrs = (
                        key_cache_ptr
                        + pid_t_slot * key_cache_stride_t
                        + pid_hk * key_cache_stride_h
                        + dx_offs[:, None] * key_cache_stride_d
                        + pid_b * key_cache_stride_b
                        + x_offs[None, :] * key_cache_stride_x
                    )
                tl.store(k_out_ptrs, k_pe.to(key_cache_ptr.dtype.element_ty))
                v_ptrs = (
                    v_ptr
                    + pid_t * v_stride_t
                    + pid_hk * v_stride_h
                    + d_pe_offs * v_stride_d
                )
                if HAVE_V_SCALE:
                    v_scale = tl.load(v_scale_ptr)
                else:
                    v_scale = 1
                v_scale_rcprl = 1 / v_scale
                v = tl.load(v_ptrs) * v_scale_rcprl
                if VALUE_SHUFFLE_LAYOUT:
                    slot_chunk = pid_b // X_SIZE
                    x_off = pid_b % X_SIZE
                    v_out_ptrs = (
                        value_cache_ptr
                        + pid_t_slot * value_cache_stride_t
                        + pid_hk * value_cache_stride_h
                        + slot_chunk * value_cache_stride_slot_chunk
                        + d_pe_offs.to(tl.int64) * value_cache_stride_d
                        + x_off * value_cache_stride_x
                    )
                else:
                    v_out_ptrs = (
                        value_cache_ptr
                        + pid_t_slot * value_cache_stride_t
                        + pid_hk * value_cache_stride_h
                        + d_pe_offs.to(tl.int64) * value_cache_stride_d
                        + pid_b * value_cache_stride_b
                    )
                if CERTIFY:
                    tl.static_assert(value_cache_ptr.dtype.element_ty == tl.float8e4nv)
                    tl.static_assert(not VALUE_SHUFFLE_LAYOUT)
                    tl.static_assert(
                        BLOCK_D_pe == 64
                        and BLOCK_SIZE == 64
                        and FLASH_LAYOUT
                        and (not HAS_SWA)
                    )
                    tl.static_assert(CERT_CAPACITY > 0 and CERT_CAPACITY % 64 == 0)
                    cert_mask = (pid_slot >= 0) & (pid_slot < CERT_CAPACITY)
                    cert_offset = pid_slot // 64 * KH + pid_hk
                    cert_bit = tl.full((), 1, tl.uint64) << (pid_slot & 63).to(
                        tl.uint64
                    )
                    tl.atomic_and(
                        certificate_words_ptr + cert_offset,
                        ~cert_bit.to(tl.int64),
                        mask=cert_mask,
                        sem="acquire" if CERT_ORDERED else "relaxed",
                        scope="gpu",
                    )
                tl.store(v_out_ptrs, v.to(value_cache_ptr.dtype.element_ty))
                if CERTIFY:
                    cert_codes = v.to(value_cache_ptr.dtype.element_ty).to(
                        tl.uint8, bitcast=True
                    )
                    cert_finite = (
                        tl.sum((cert_codes & 127 != 127).to(tl.int32), 0) == 64
                    )
                    cert_enabled = tl.load(certificate_enabled_ptr) != 0
                    tl.atomic_or(
                        certificate_words_ptr + cert_offset,
                        cert_bit,
                        mask=cert_mask & (pid_slot > 0) & cert_finite & cert_enabled,
                        sem="release" if CERT_ORDERED else "relaxed",
                        scope="gpu",
                    )
    else:
        pid = pid - T * QH + T * KH
        if pid < T_slot * KH:
            pid_t = pid // KH
            pid_hk = pid % KH
            pid_slot = tl.load(slot_mapping_ptr + pid_t).to(tl.int64)
            if HAS_SWA:
                pid_slot = tl.load(swa_slot_mapping_ptr + pid_slot)
            if pid_slot >= 0:
                pid_t_slot = pid_slot // BLOCK_SIZE
                pid_b = pid_slot % BLOCK_SIZE
                if HAVE_K_SCALE:
                    k_scale = tl.load(k_scale_ptr)
                else:
                    k_scale = 1
                k_ptrs = (
                    k_ptr
                    + pid_t * k_stride_t
                    + pid_hk * k_stride_h
                    + d_pe_offs * k_stride_d
                )
                k_pe = tl.load(k_ptrs)
                k_out_ptrs = (
                    k_out_ptr
                    + pid_t * k_out_stride_t
                    + pid_hk * k_out_stride_h
                    + d_pe_offs * k_out_stride_d
                )
                tl.store(k_out_ptrs, k_pe.to(k_out_ptr.dtype.element_ty))
                k_scale_rcprl = 1 / k_scale
                k_pe = k_pe * k_scale_rcprl
                if FLASH_LAYOUT:
                    k_out_ptrs = (
                        key_cache_ptr
                        + pid_t_slot * key_cache_stride_t
                        + d_pe_offs * key_cache_stride_d
                        + pid_b * key_cache_stride_b
                        + pid_hk * key_cache_stride_h
                    )
                else:
                    k_pe = tl.reshape(k_pe, (BLOCK_D_pe // X_SIZE, X_SIZE))
                    dx_offs = tl.arange(0, BLOCK_D_pe // X_SIZE).to(tl.int64)
                    x_offs = tl.arange(0, X_SIZE).to(tl.int64)
                    k_out_ptrs = (
                        key_cache_ptr
                        + pid_t_slot * key_cache_stride_t
                        + pid_hk * key_cache_stride_h
                        + dx_offs[:, None] * key_cache_stride_d
                        + pid_b * key_cache_stride_b
                        + x_offs[None, :] * key_cache_stride_x
                    )
                tl.store(k_out_ptrs, k_pe.to(key_cache_ptr.dtype.element_ty))
                v_ptrs = (
                    v_ptr
                    + pid_t * v_stride_t
                    + pid_hk * v_stride_h
                    + d_pe_offs * v_stride_d
                )
                if HAVE_V_SCALE:
                    v_scale = tl.load(v_scale_ptr)
                else:
                    v_scale = 1
                v_scale_rcprl = 1 / v_scale
                v = tl.load(v_ptrs) * v_scale_rcprl
                if VALUE_SHUFFLE_LAYOUT:
                    slot_chunk = pid_b // X_SIZE
                    x_off = pid_b % X_SIZE
                    v_out_ptrs = (
                        value_cache_ptr
                        + pid_t_slot * value_cache_stride_t
                        + pid_hk * value_cache_stride_h
                        + slot_chunk * value_cache_stride_slot_chunk
                        + d_pe_offs * value_cache_stride_d
                        + x_off * value_cache_stride_x
                    )
                else:
                    v_out_ptrs = (
                        value_cache_ptr
                        + pid_t_slot * value_cache_stride_t
                        + pid_hk * value_cache_stride_h
                        + d_pe_offs * value_cache_stride_d
                        + pid_b * value_cache_stride_b
                    )
                if CERTIFY:
                    tl.static_assert(value_cache_ptr.dtype.element_ty == tl.float8e4nv)
                    tl.static_assert(not VALUE_SHUFFLE_LAYOUT)
                    tl.static_assert(
                        BLOCK_D_pe == 64
                        and BLOCK_SIZE == 64
                        and FLASH_LAYOUT
                        and (not HAS_SWA)
                    )
                    tl.static_assert(CERT_CAPACITY > 0 and CERT_CAPACITY % 64 == 0)
                    cert_mask = (pid_slot >= 0) & (pid_slot < CERT_CAPACITY)
                    cert_offset = pid_slot // 64 * KH + pid_hk
                    cert_bit = tl.full((), 1, tl.uint64) << (pid_slot & 63).to(
                        tl.uint64
                    )
                    tl.atomic_and(
                        certificate_words_ptr + cert_offset,
                        ~cert_bit.to(tl.int64),
                        mask=cert_mask,
                        sem="acquire" if CERT_ORDERED else "relaxed",
                        scope="gpu",
                    )
                tl.store(v_out_ptrs, v.to(value_cache_ptr.dtype.element_ty))
                if CERTIFY:
                    cert_codes = v.to(value_cache_ptr.dtype.element_ty).to(
                        tl.uint8, bitcast=True
                    )
                    cert_finite = (
                        tl.sum((cert_codes & 127 != 127).to(tl.int32), 0) == 64
                    )
                    cert_enabled = tl.load(certificate_enabled_ptr) != 0
                    tl.atomic_or(
                        certificate_words_ptr + cert_offset,
                        cert_bit,
                        mask=cert_mask & (pid_slot > 0) & cert_finite & cert_enabled,
                        sem="release" if CERT_ORDERED else "relaxed",
                        scope="gpu",
                    )


@triton.jit
def _fused_qk_rope_cache_tiled_kernel_certificate(
    q_ptr,
    k_ptr,
    v_ptr,
    pos_ptr,
    cos_sin_ptr,
    offs_ptr,
    key_cache_ptr,
    value_cache_ptr,
    slot_mapping_ptr,
    swa_slot_mapping_ptr,
    q_out_ptr,
    k_out_ptr,
    T,
    q_stride_t,
    q_stride_h,
    k_stride_t,
    k_stride_h,
    v_stride_t,
    v_stride_h,
    cos_sin_stride_t,
    q_out_stride_t,
    q_out_stride_h,
    k_out_stride_t,
    k_out_stride_h,
    key_cache_stride_t,
    key_cache_stride_b,
    key_cache_stride_h,
    value_cache_stride_t,
    value_cache_stride_b,
    value_cache_stride_h,
    k_scale_ptr,
    v_scale_ptr,
    certificate_words_ptr,
    certificate_enabled_ptr,
    QH: tl.constexpr,
    KH: tl.constexpr,
    HB: tl.constexpr,
    BLOCK_T: tl.constexpr,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAVE_POS: tl.constexpr,
    HAVE_K_SCALE: tl.constexpr,
    HAVE_V_SCALE: tl.constexpr,
    HAS_SWA: tl.constexpr,
    CERTIFY: tl.constexpr = False,
    CERT_CAPACITY: tl.constexpr = 0,
    CERT_ORDERED: tl.constexpr = True,
):
    HALF: tl.constexpr = D // 2
    pid_t = tl.program_id(0)
    pid_g = tl.program_id(1)
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T
    t64 = t_offs.to(tl.int64)
    d_offs = tl.arange(0, HALF)
    pos = tl.load(pos_ptr + t_offs, mask=t_mask, other=0).to(tl.int64)
    if HAVE_POS:
        pos = pos + tl.load(offs_ptr + t_offs, mask=t_mask, other=0).to(tl.int64)
    cs_offs = pos[:, None] * cos_sin_stride_t + d_offs[None, :]
    cos = tl.load(cos_sin_ptr + cs_offs, mask=t_mask[:, None], other=0.0)
    sin = tl.load(cos_sin_ptr + cs_offs + HALF, mask=t_mask[:, None], other=0.0)
    cos3 = cos[:, None, :]
    sin3 = sin[:, None, :]
    if pid_g < QH // HB:
        h_offs = pid_g * HB + tl.arange(0, HB)
        q_m3 = t_mask[:, None, None]
        q_src = (
            q_ptr
            + t64[:, None, None] * q_stride_t
            + h_offs[None, :, None] * q_stride_h
            + d_offs[None, None, :]
        )
        q_x1 = tl.load(q_src, mask=q_m3, other=0.0)
        q_x2 = tl.load(q_src + HALF, mask=q_m3, other=0.0)
        q_o1 = tl.fma(q_x1.to(tl.float32), cos3, (-q_x2).to(tl.float32) * sin3)
        q_o2 = tl.fma(q_x2.to(tl.float32), cos3, q_x1.to(tl.float32) * sin3)
        q_dst = (
            q_out_ptr
            + t64[:, None, None] * q_out_stride_t
            + h_offs[None, :, None] * q_out_stride_h
            + d_offs[None, None, :]
        )
        tl.store(q_dst, _to_q_out(q_o1, q_out_ptr.dtype.element_ty), mask=q_m3)
        tl.store(q_dst + HALF, _to_q_out(q_o2, q_out_ptr.dtype.element_ty), mask=q_m3)
    else:
        slot = tl.load(slot_mapping_ptr + t_offs, mask=t_mask, other=-1).to(tl.int64)
        if HAS_SWA:
            slot = tl.load(
                swa_slot_mapping_ptr + slot, mask=t_mask & (slot >= 0), other=-1
            ).to(tl.int64)
        s_mask = t_mask & (slot >= 0)
        page = slot // BLOCK_SIZE
        in_page = slot % BLOCK_SIZE
        kh_offs = tl.arange(0, KH)
        m3 = s_mask[:, None, None]
        src = (
            k_ptr
            + t64[:, None, None] * k_stride_t
            + kh_offs[None, :, None] * k_stride_h
            + d_offs[None, None, :]
        )
        x1 = tl.load(src, mask=m3, other=0.0)
        x2 = tl.load(src + HALF, mask=m3, other=0.0)
        o1 = tl.fma(x1.to(tl.float32), cos3, (-x2).to(tl.float32) * sin3)
        o2 = tl.fma(x2.to(tl.float32), cos3, x1.to(tl.float32) * sin3)
        dst = (
            k_out_ptr
            + t64[:, None, None] * k_out_stride_t
            + kh_offs[None, :, None] * k_out_stride_h
            + d_offs[None, None, :]
        )
        tl.store(dst, o1.to(k_out_ptr.dtype.element_ty), mask=m3)
        tl.store(dst + HALF, o2.to(k_out_ptr.dtype.element_ty), mask=m3)
        if HAVE_K_SCALE:
            k_scale = tl.load(k_scale_ptr)
        else:
            k_scale = 1
        k_rcp = 1 / k_scale
        o1 = o1 * k_rcp
        o2 = o2 * k_rcp
        kc = (
            key_cache_ptr
            + page[:, None, None] * key_cache_stride_t
            + in_page[:, None, None] * key_cache_stride_b
            + kh_offs[None, :, None] * key_cache_stride_h
            + d_offs[None, None, :]
        )
        tl.store(kc, o1.to(key_cache_ptr.dtype.element_ty), mask=m3)
        tl.store(kc + HALF, o2.to(key_cache_ptr.dtype.element_ty), mask=m3)
        if HAVE_V_SCALE:
            v_scale = tl.load(v_scale_ptr)
        else:
            v_scale = 1
        v_rcp = 1 / v_scale
        d_full = tl.arange(0, D)
        vsrc = (
            v_ptr
            + t64[:, None, None] * v_stride_t
            + kh_offs[None, :, None] * v_stride_h
            + d_full[None, None, :]
        )
        v = tl.load(vsrc, mask=m3, other=0.0) * v_rcp
        vc = (
            value_cache_ptr
            + page[:, None, None] * value_cache_stride_t
            + in_page[:, None, None] * value_cache_stride_b
            + kh_offs[None, :, None] * value_cache_stride_h
            + d_full[None, None, :]
        )
        if CERTIFY:
            tl.static_assert(value_cache_ptr.dtype.element_ty == tl.float8e4nv)
            tl.static_assert(D == 64 and BLOCK_SIZE == 64 and (not HAS_SWA))
            tl.static_assert(CERT_CAPACITY > 0 and CERT_CAPACITY % 64 == 0)
            cert_slot = slot[:, None]
            cert_head = kh_offs[None, :]
            cert_mask = s_mask[:, None] & (cert_slot < CERT_CAPACITY)
            cert_offset = cert_slot // 64 * KH + cert_head
            cert_bit = tl.full((BLOCK_T, 1), 1, tl.uint64) << (cert_slot & 63).to(
                tl.uint64
            )
            tl.atomic_and(
                certificate_words_ptr + cert_offset,
                ~cert_bit.to(tl.int64),
                mask=cert_mask,
                sem="acquire" if CERT_ORDERED else "relaxed",
                scope="gpu",
            )
        tl.store(vc, v.to(value_cache_ptr.dtype.element_ty), mask=m3)
        if CERTIFY:
            cert_codes = v.to(value_cache_ptr.dtype.element_ty).to(
                tl.uint8, bitcast=True
            )
            cert_finite = tl.sum((cert_codes & 127 != 127).to(tl.int32), 2) == 64
            cert_enabled = tl.load(certificate_enabled_ptr) != 0
            tl.atomic_or(
                certificate_words_ptr + cert_offset,
                cert_bit,
                mask=cert_mask & (cert_slot > 0) & cert_finite & cert_enabled,
                sem="release" if CERT_ORDERED else "relaxed",
                scope="gpu",
            )
