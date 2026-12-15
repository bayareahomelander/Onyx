"""Optional Triton fused kernels for GraphDraftBackend (Linux CUDA).

All kernels capture cleanly inside torch.cuda.CUDAGraph(). On platforms without
Triton (e.g. Windows), GraphDraftBackend falls back seamlessly to its optimized
pure-PyTorch graph path.
"""

from __future__ import annotations

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - platform dependent
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


def triton_available(head_dim: int) -> bool:
    """Return True when Triton is usable and head_dim is a supported power of 2."""
    return _TRITON_AVAILABLE and head_dim in (64, 128, 256)


if _TRITON_AVAILABLE:

    @triton.jit
    def rmsnorm_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        stride_x,
        stride_y,
        N: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / N
        rstd = tl.rsqrt(var + EPS)
        y = (x * rstd).to(tl.float16).to(tl.float32) * w
        tl.store(Y_ptr + row * stride_y + cols, y.to(tl.float16), mask=mask)

    @triton.jit
    def rmsnorm_gemv_oneshot_kernel(
        H_ptr,
        NW_ptr,
        W_ptr,
        B_ptr,
        Out_ptr,
        stride_h,
        stride_w,
        stride_out,
        N: tl.constexpr,
        K: tl.constexpr,
        EPS: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused RMSNorm(H) @ W.T (+ bias) with a single unrolled K load."""
        row = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_n = offs_n < N
        mask_k = offs_k < K
        h = tl.load(H_ptr + row * stride_h + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        nw = tl.load(NW_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        var = tl.sum(h * h, axis=0) / K
        x = (h * tl.rsqrt(var + EPS)).to(tl.float16).to(tl.float32) * nw
        w = tl.load(
            W_ptr + offs_n[:, None] * stride_w + offs_k[None, :],
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = tl.sum(w * x[None, :], axis=1)
        if HAS_BIAS:
            acc += tl.load(B_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        tl.store(Out_ptr + row * stride_out + offs_n, acc.to(tl.float16), mask=mask_n)

    @triton.jit
    def gemv_res_oneshot_kernel(
        X_ptr,
        W_ptr,
        Res_ptr,
        Out_ptr,
        stride_x,
        stride_w,
        stride_out,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused X @ W.T + Res with a single unrolled K load."""
        row = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_n = offs_n < N
        mask_k = offs_k < K
        x = tl.load(X_ptr + row * stride_x + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        w = tl.load(
            W_ptr + offs_n[:, None] * stride_w + offs_k[None, :],
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = tl.sum(w * x[None, :], axis=1)
        acc += tl.load(Res_ptr + row * stride_out + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        tl.store(Out_ptr + row * stride_out + offs_n, acc.to(tl.float16), mask=mask_n)

    @triton.jit
    def rmsnorm_silu_mul_oneshot_kernel(
        H_ptr,
        NW_ptr,
        WG_ptr,
        WU_ptr,
        Out_ptr,
        stride_h,
        stride_w,
        stride_out,
        N: tl.constexpr,
        K: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused RMSNorm(H) -> SiLU(WG @ x) * (WU @ x) with sequential WG/WU register reuse."""
        row = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_n = offs_n < N
        mask_k = offs_k < K
        h = tl.load(H_ptr + row * stride_h + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        nw = tl.load(NW_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        var = tl.sum(h * h, axis=0) / K
        x = (h * tl.rsqrt(var + EPS)).to(tl.float16).to(tl.float32) * nw
        w_offs = offs_n[:, None] * stride_w + offs_k[None, :]
        w_mask = mask_n[:, None] & mask_k[None, :]
        wg = tl.load(WG_ptr + w_offs, mask=w_mask, other=0.0).to(tl.float32)
        acc_g = tl.sum(wg * x[None, :], axis=1)
        gate = acc_g * tl.sigmoid(acc_g)
        wu = tl.load(WU_ptr + w_offs, mask=w_mask, other=0.0).to(tl.float32)
        acc_u = tl.sum(wu * x[None, :], axis=1)
        tl.store(Out_ptr + row * stride_out + offs_n, (gate * acc_u).to(tl.float16), mask=mask_n)

    @triton.jit
    def lm_head_oneshot_stats_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        Out_max_ptr,
        Out_idx_ptr,
        Out_sum_ptr,
        V: tl.constexpr,
        K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Single-shot lm_head GEMV + per-block (max, argmax, sum_exp)."""
        pid = tl.program_id(0)
        offs_v = pid * BLOCK_V + tl.arange(0, BLOCK_V)
        offs_k = tl.arange(0, BLOCK_K)
        mask_v = offs_v < V
        mask_k = offs_k < K
        x = tl.load(X_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        w = tl.load(
            W_ptr + offs_v[:, None] * K + offs_k[None, :],
            mask=mask_v[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = tl.sum(w * x[None, :], axis=1)
        if HAS_BIAS:
            acc += tl.load(B_ptr + offs_v, mask=mask_v, other=0.0).to(tl.float32)
        acc = tl.where(mask_v, acc, -float("inf"))
        blk_max = tl.max(acc, axis=0)
        blk_idx = tl.min(tl.where(acc == blk_max, offs_v, V), axis=0)
        blk_sum = tl.sum(tl.where(mask_v, tl.exp(acc - blk_max), 0.0), axis=0)
        tl.store(Out_max_ptr + pid, blk_max)
        tl.store(Out_idx_ptr + pid, blk_idx)
        tl.store(Out_sum_ptr + pid, blk_sum)

    @triton.jit
    def gemv_silu_mul_kernel(
        X_ptr,
        WG_ptr,
        WU_ptr,
        Out_ptr,
        stride_x,
        stride_w,
        stride_out,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused gate_proj + up_proj + SiLU(gate) * up directly from model weights."""
        row = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)
        x_row = X_ptr + row * stride_x
        wg_base = WG_ptr + offs_n[:, None] * stride_w
        wu_base = WU_ptr + offs_n[:, None] * stride_w
        for k in range(0, K, BLOCK_K):
            offs_k = k + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K
            x = tl.load(x_row + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            wg = tl.load(
                wg_base + offs_k[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            wu = tl.load(
                wu_base + offs_k[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            acc_g += tl.sum(wg * x[None, :], axis=1)
            acc_u += tl.sum(wu * x[None, :], axis=1)
        act = (acc_g * tl.sigmoid(acc_g)) * acc_u
        tl.store(Out_ptr + row * stride_out + offs_n, act.to(tl.float16), mask=mask_n)

    @triton.jit
    def lm_head_block_stats_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        Out_max_ptr,
        Out_idx_ptr,
        Out_sum_ptr,
        V: tl.constexpr,
        K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused lm_head GEMV + per-block (max, argmax, sum_exp) without writing full logits."""
        pid = tl.program_id(0)
        offs_v = pid * BLOCK_V + tl.arange(0, BLOCK_V)
        mask_v = offs_v < V
        acc = tl.zeros((BLOCK_V,), dtype=tl.float32)
        w_base = W_ptr + offs_v[:, None] * K
        for k in range(0, K, BLOCK_K):
            offs_k = k + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K
            x = tl.load(X_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            w = tl.load(
                w_base + offs_k[None, :],
                mask=mask_v[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(w * x[None, :], axis=1)
        if HAS_BIAS:
            acc += tl.load(B_ptr + offs_v, mask=mask_v, other=0.0).to(tl.float32)
        acc = tl.where(mask_v, acc, -float("inf"))
        blk_max = tl.max(acc, axis=0)
        blk_idx = tl.min(tl.where(acc == blk_max, offs_v, V), axis=0)
        blk_sum = tl.sum(tl.where(mask_v, tl.exp(acc - blk_max), 0.0), axis=0)
        tl.store(Out_max_ptr + pid, blk_max)
        tl.store(Out_idx_ptr + pid, blk_idx)
        tl.store(Out_sum_ptr + pid, blk_sum)

    @triton.jit
    def lm_head_reduce_kernel(
        In_max_ptr,
        In_idx_ptr,
        In_sum_ptr,
        Out_pair_ptr,
        N_BLKS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Reduce per-block lm_head stats into [token_id_f64, max_prob_f64]."""
        g_max = -float("inf")
        g_idx = 0
        for start in range(0, N_BLKS, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N_BLKS
            ms = tl.load(In_max_ptr + offs, mask=mask, other=-float("inf"))
            idxs = tl.load(In_idx_ptr + offs, mask=mask, other=0)
            b_max = tl.max(ms, axis=0)
            if b_max > g_max:
                g_max = b_max
                g_idx = tl.min(tl.where(mask & (ms == b_max), idxs, 2147483647), axis=0)
            elif b_max == g_max:
                cand = tl.min(tl.where(mask & (ms == b_max), idxs, 2147483647), axis=0)
                g_idx = tl.minimum(g_idx, cand)
        g_sum = 0.0
        for start in range(0, N_BLKS, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N_BLKS
            ms = tl.load(In_max_ptr + offs, mask=mask, other=-float("inf"))
            ss = tl.load(In_sum_ptr + offs, mask=mask, other=0.0)
            g_sum += tl.sum(tl.where(mask, ss * tl.exp(ms - g_max), 0.0), axis=0)
        tl.store(Out_pair_ptr + 0, g_idx.to(tl.float64))
        tl.store(Out_pair_ptr + 1, (1.0 / g_sum).to(tl.float64))

    @triton.jit
    def gqa_decode_reduce_small_kernel(
        Part_out_ptr,
        Part_m_ptr,
        Part_l_ptr,
        Out_ptr,
        HQ: tl.constexpr,
        D: tl.constexpr,
        NSPLIT: tl.constexpr,
        stride_po_w,
        stride_po_h,
        stride_pm_w,
        stride_pm_h,
    ):
        """Vectorized reduction over a small power-of-2 split count (e.g. 4)."""
        wh = tl.program_id(0)
        w_idx = wh // HQ
        qh = wh % HQ
        d_offs = tl.arange(0, D)
        s_offs = tl.arange(0, NSPLIT)
        pm_base = w_idx * stride_pm_w + qh * stride_pm_h
        ms = tl.load(Part_m_ptr + pm_base + s_offs)
        ls = tl.load(Part_l_ptr + pm_base + s_offs)
        m_max = tl.max(ms, axis=0)
        ws = tl.where(ls > 0.0, tl.exp(ms - m_max), 0.0)
        l_sum = tl.sum(ws * ls, axis=0)
        po_base = w_idx * stride_po_w + qh * stride_po_h
        p_outs = tl.load(Part_out_ptr + po_base + s_offs[:, None] * D + d_offs[None, :])
        acc = tl.sum(ws[:, None] * p_outs, axis=0)
        tl.store(Out_ptr + wh * D + d_offs, (acc / l_sum).to(tl.float16))

    @triton.jit
    def silu_mul_kernel(
        GU_ptr,
        Y_ptr,
        stride_gu,
        stride_y,
        I: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        pid = tl.program_id(1)
        cols = pid * BLOCK + tl.arange(0, BLOCK)
        mask = cols < I
        g = tl.load(GU_ptr + row * stride_gu + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(GU_ptr + row * stride_gu + I + cols, mask=mask, other=0.0).to(tl.float32)
        y = (g * tl.sigmoid(g)) * u
        tl.store(Y_ptr + row * stride_y + cols, y.to(tl.float16), mask=mask)

    @triton.jit
    def qknorm_rope_kv_kernel(
        QKV_ptr,
        QN_ptr,
        KN_ptr,
        COS_ptr,
        SIN_ptr,
        POS_ptr,
        Q_out_ptr,
        K_cache_ptr,
        V_cache_ptr,
        HQ: tl.constexpr,
        HK: tl.constexpr,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        HAS_QKNORM: tl.constexpr,
        EPS: tl.constexpr,
        stride_qkv_row,
        stride_kc_h,
    ):
        w_idx = tl.program_id(0)
        h_idx = tl.program_id(1)
        pos = tl.load(POS_ptr + w_idx)
        offs = tl.arange(0, HALF_D)
        base_qkv = w_idx * stride_qkv_row + h_idx * D
        x0 = tl.load(QKV_ptr + base_qkv + offs).to(tl.float32)
        x1 = tl.load(QKV_ptr + base_qkv + HALF_D + offs).to(tl.float32)
        if HAS_QKNORM:
            var = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / D
            rstd = tl.rsqrt(var + EPS)
            if h_idx < HQ:
                w0 = tl.load(QN_ptr + offs).to(tl.float32)
                w1 = tl.load(QN_ptr + HALF_D + offs).to(tl.float32)
            else:
                w0 = tl.load(KN_ptr + offs).to(tl.float32)
                w1 = tl.load(KN_ptr + HALF_D + offs).to(tl.float32)
            x0 = (x0 * rstd).to(tl.float16).to(tl.float32) * w0
            x1 = (x1 * rstd).to(tl.float16).to(tl.float32) * w1
        c0 = tl.load(COS_ptr + pos * D + offs).to(tl.float32)
        c1 = tl.load(COS_ptr + pos * D + HALF_D + offs).to(tl.float32)
        s0 = tl.load(SIN_ptr + pos * D + offs).to(tl.float32)
        s1 = tl.load(SIN_ptr + pos * D + HALF_D + offs).to(tl.float32)
        o0 = (x0 * c0 - x1 * s0).to(tl.float16)
        o1 = (x1 * c1 + x0 * s1).to(tl.float16)
        if h_idx < HQ:
            q_base = (w_idx * HQ + h_idx) * D
            tl.store(Q_out_ptr + q_base + offs, o0)
            tl.store(Q_out_ptr + q_base + HALF_D + offs, o1)
        else:
            kh = h_idx - HQ
            kc_base = kh * stride_kc_h + pos * D
            tl.store(K_cache_ptr + kc_base + offs, o0)
            tl.store(K_cache_ptr + kc_base + HALF_D + offs, o1)
            v_src = w_idx * stride_qkv_row + (HQ + HK + kh) * D
            v0 = tl.load(QKV_ptr + v_src + offs)
            v1 = tl.load(QKV_ptr + v_src + HALF_D + offs)
            tl.store(V_cache_ptr + kc_base + offs, v0)
            tl.store(V_cache_ptr + kc_base + HALF_D + offs, v1)

    @triton.jit
    def gqa_decode_single_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        POS_ptr,
        Out_ptr,
        SCALE: tl.constexpr,
        HQ: tl.constexpr,
        GROUP: tl.constexpr,
        D: tl.constexpr,
        SPAN: tl.constexpr,
        BLOCK_N: tl.constexpr,
        stride_k_h,
        stride_v_h,
    ):
        wh = tl.program_id(0)
        w_idx = wh // HQ
        qh = wh % HQ
        kh = qh // GROUP
        pos = tl.load(POS_ptr + w_idx)
        d_offs = tl.arange(0, D)
        q = tl.load(Q_ptr + wh * D + d_offs).to(tl.float32) * SCALE
        k_base = K_ptr + kh * stride_k_h
        v_base = V_ptr + kh * stride_v_h
        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([D], dtype=tl.float32)
        for start in range(0, SPAN, BLOCK_N):
            if start <= pos:
                n_offs = start + tl.arange(0, BLOCK_N)
                valid = n_offs <= pos
                k = tl.load(
                    k_base + n_offs[:, None] * D + d_offs[None, :],
                    mask=valid[:, None],
                    other=0.0,
                ).to(tl.float32)
                qk = tl.sum(k * q[None, :], axis=1)
                qk = tl.where(valid, qk, -float("inf"))
                m_ij = tl.max(qk, axis=0)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(qk - m_new)
                l_i = l_i * alpha + tl.sum(p, axis=0)
                v = tl.load(
                    v_base + n_offs[:, None] * D + d_offs[None, :],
                    mask=valid[:, None],
                    other=0.0,
                ).to(tl.float32)
                acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
                m_i = m_new
        tl.store(Out_ptr + wh * D + d_offs, (acc / l_i).to(tl.float16))

    @triton.jit
    def gqa_decode_splitk_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        POS_ptr,
        Part_out_ptr,
        Part_m_ptr,
        Part_l_ptr,
        SCALE: tl.constexpr,
        HQ: tl.constexpr,
        GROUP: tl.constexpr,
        D: tl.constexpr,
        CHUNK_SZ: tl.constexpr,
        BLOCK_N: tl.constexpr,
        stride_k_h,
        stride_v_h,
        stride_po_w,
        stride_po_h,
        stride_pm_w,
        stride_pm_h,
    ):
        wh = tl.program_id(0)
        ch = tl.program_id(1)
        w_idx = wh // HQ
        qh = wh % HQ
        kh = qh // GROUP
        pos = tl.load(POS_ptr + w_idx)
        d_offs = tl.arange(0, D)
        chunk_start = ch * CHUNK_SZ
        pm_idx = w_idx * stride_pm_w + qh * stride_pm_h + ch
        po_base = w_idx * stride_po_w + qh * stride_po_h + ch * D

        if chunk_start > pos:
            tl.store(Part_m_ptr + pm_idx, -float("inf"))
            tl.store(Part_l_ptr + pm_idx, 0.0)
            tl.store(Part_out_ptr + po_base + d_offs, tl.zeros([D], dtype=tl.float32))
            return

        q = tl.load(Q_ptr + wh * D + d_offs).to(tl.float32) * SCALE
        k_base = K_ptr + kh * stride_k_h
        v_base = V_ptr + kh * stride_v_h
        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([D], dtype=tl.float32)
        for rel in range(0, CHUNK_SZ, BLOCK_N):
            if chunk_start + rel <= pos:
                n_offs = chunk_start + rel + tl.arange(0, BLOCK_N)
                valid = n_offs <= pos
                k = tl.load(
                    k_base + n_offs[:, None] * D + d_offs[None, :],
                    mask=valid[:, None],
                    other=0.0,
                ).to(tl.float32)
                qk = tl.sum(k * q[None, :], axis=1)
                qk = tl.where(valid, qk, -float("inf"))
                m_ij = tl.max(qk, axis=0)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(qk - m_new)
                l_i = l_i * alpha + tl.sum(p, axis=0)
                v = tl.load(
                    v_base + n_offs[:, None] * D + d_offs[None, :],
                    mask=valid[:, None],
                    other=0.0,
                ).to(tl.float32)
                acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
                m_i = m_new
        tl.store(Part_m_ptr + pm_idx, m_i)
        tl.store(Part_l_ptr + pm_idx, l_i)
        tl.store(Part_out_ptr + po_base + d_offs, acc)

    @triton.jit
    def gqa_decode_reduce_kernel(
        Part_out_ptr,
        Part_m_ptr,
        Part_l_ptr,
        Out_ptr,
        HQ: tl.constexpr,
        D: tl.constexpr,
        NUM_CHUNKS: tl.constexpr,
        MAX_C_POW2: tl.constexpr,
        stride_po_w,
        stride_po_h,
        stride_pm_w,
        stride_pm_h,
    ):
        wh = tl.program_id(0)
        w_idx = wh // HQ
        qh = wh % HQ
        d_offs = tl.arange(0, D)
        c_offs = tl.arange(0, MAX_C_POW2)
        c_mask = c_offs < NUM_CHUNKS
        pm_base = w_idx * stride_pm_w + qh * stride_pm_h
        ms = tl.load(Part_m_ptr + pm_base + c_offs, mask=c_mask, other=-float("inf"))
        ls = tl.load(Part_l_ptr + pm_base + c_offs, mask=c_mask, other=0.0)
        m_max = tl.max(ms, axis=0)
        ws = tl.where(c_mask & (ls > 0.0), tl.exp(ms - m_max), 0.0)
        l_sum = tl.sum(ws * ls, axis=0)
        po_base = w_idx * stride_po_w + qh * stride_po_h
        acc = tl.zeros([D], dtype=tl.float32)
        for ch in range(NUM_CHUNKS):
            m_c = tl.load(Part_m_ptr + pm_base + ch)
            l_c = tl.load(Part_l_ptr + pm_base + ch)
            if l_c > 0.0:
                w_c = tl.exp(m_c - m_max)
                p_out = tl.load(Part_out_ptr + po_base + ch * D + d_offs)
                acc += w_c * p_out
        tl.store(Out_ptr + wh * D + d_offs, (acc / l_sum).to(tl.float16))

    def next_power_of_2(value: int) -> int:
        return triton.next_power_of_2(value)

    def cdiv(a: int, b: int) -> int:
        return triton.cdiv(a, b)
