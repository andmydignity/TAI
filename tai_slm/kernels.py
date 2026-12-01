import math
import torch
import triton
import triton.language as tl


# =========================================================
# 1. TRITON KERNELS: Sparse Top-K MoE (Autotuned + Bandwidth-Optimized)
#    - @triton.autotune: RTX 3050 / 4090 / A100 / H100 taşınabilirliği
#    - L2 cache swizzling (GROUP_SIZE_M)
#    - h (SiLU çıktısı) backward için VRAM'de TUTULMAZ: dW2 register'da yeniden hesaplar!
# =========================================================
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 4}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 4}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 4}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_K": 64, "GROUP_SIZE_M": 4}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 32, "BLOCK_K": 32, "GROUP_SIZE_M": 4}, num_warps=2, num_stages=2),
    ],
    key=["D_in", "D_out", "FUSE_MODE"],
)
@triton.jit
def sparse_moe_gemm_kernel(
    A_ptr, W_ptr, Out_ptr, Z_ptr,
    sorted_in_ptr,
    sorted_out_ptr,
    block_expert_ptr,
    num_m_blocks,
    D_in, D_out,
    stride_am, stride_ak,
    stride_we, stride_wk, stride_wn,
    stride_om, stride_on,
    stride_zm, stride_zn,
    FUSE_MODE: tl.constexpr,  # 0: yok, 1: SiLU fwd+save z1 (train), 2: SiLU bwd, 3: SiLU fwd only (infer, z1 yok!)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    # L2 Cache Swizzling (ağırlık tile'larının L2'de tekrar kullanımı için)
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(D_out, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_m_blocks - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    expert_id = tl.load(block_expert_ptr + pid_m)
    if expert_id < 0:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    in_ids = tl.load(sorted_in_ptr + offs_m)
    out_ids = tl.load(sorted_out_ptr + offs_m)
    valid_m = in_ids >= 0
    safe_in_ids = tl.where(valid_m, in_ids, 0)
    safe_out_ids = tl.where(valid_m, out_ids, 0)

    w_base = W_ptr + expert_id * stride_we
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, D_in, BLOCK_K):
        k_idx = k + offs_k
        k_mask = k_idx < D_in

        a_ptrs = A_ptr + safe_in_ids[:, None] * stride_am + k_idx[None, :] * stride_ak
        a_tile = tl.load(a_ptrs, mask=valid_m[:, None] & k_mask[None, :], other=0.0)

        w_ptrs = w_base + k_idx[:, None] * stride_wk + offs_n[None, :] * stride_wn
        w_tile = tl.load(w_ptrs, mask=k_mask[:, None] & (offs_n[None, :] < D_out), other=0.0)

        acc = tl.dot(a_tile, w_tile, acc)

    out_mask = valid_m[:, None] & (offs_n[None, :] < D_out)

    if FUSE_MODE == 1:
        z_ptrs = Z_ptr + safe_out_ids[:, None] * stride_zm + offs_n[None, :] * stride_zn
        tl.store(z_ptrs, acc.to(Z_ptr.dtype.element_ty), mask=out_mask)
        acc = acc * tl.sigmoid(acc)
    elif FUSE_MODE == 3:
        # Inference modu: z1 VRAM'e yazılmaz (%50 daha az yazma bant genişliği & VRAM!)
        acc = acc * tl.sigmoid(acc)
    elif FUSE_MODE == 2:
        z_ptrs = Z_ptr + safe_out_ids[:, None] * stride_zm + offs_n[None, :] * stride_zn
        z_tile = tl.load(z_ptrs, mask=out_mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(z_tile)
        silu_grad = sig * (1.0 + z_tile * (1.0 - sig))
        acc = acc * silu_grad

    out_ptrs = Out_ptr + safe_out_ids[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, acc.to(Out_ptr.dtype.element_ty), mask=out_mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_K": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_K": 64, "BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_K": 128, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_K": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_K": 64, "BLOCK_N": 64}, num_warps=8, num_stages=3),
    ],
    key=["D_k", "D_n", "APPLY_SILU_A"],
)
@triton.jit
def sparse_moe_dw_kernel(
    A_ptr, B_ptr, dW_ptr,
    sorted_a_ptr,
    sorted_b_ptr,
    exp_starts_ptr,
    exp_ends_ptr,
    D_k, D_n,
    stride_am, stride_ak,
    stride_bm, stride_bn,
    stride_dwe, stride_dwk, stride_dwn,
    APPLY_SILU_A: tl.constexpr,  # True ise A=z1 okunur, register'da silu(z1) hesaplanır (h VRAM'i sıfır!)
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_e = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_n = tl.program_id(2)

    start = tl.load(exp_starts_ptr + pid_e)
    end = tl.load(exp_ends_ptr + pid_e)

    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_mask = offs_k < D_k
    n_mask = offs_n < D_n

    acc = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)

    for m in range(start, end, BLOCK_M):
        m_idx = m + tl.arange(0, BLOCK_M)
        m_mask = m_idx < end

        a_ids = tl.load(sorted_a_ptr + m_idx, mask=m_mask, other=0)
        b_ids = tl.load(sorted_b_ptr + m_idx, mask=m_mask, other=0)

        a_ptrs = A_ptr + a_ids[None, :] * stride_am + offs_k[:, None] * stride_ak
        a_tile_t = tl.load(a_ptrs, mask=k_mask[:, None] & m_mask[None, :], other=0.0)

        if APPLY_SILU_A:
            a_f32 = a_tile_t.to(tl.float32)
            a_tile_t = (a_f32 * tl.sigmoid(a_f32)).to(A_ptr.dtype.element_ty)

        b_ptrs = B_ptr + b_ids[:, None] * stride_bm + offs_n[None, :] * stride_bn
        b_tile = tl.load(b_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)

        acc = tl.dot(a_tile_t, b_tile, acc)

    dw_ptrs = dW_ptr + pid_e * stride_dwe + offs_k[:, None] * stride_dwk + offs_n[None, :] * stride_dwn
    tl.store(dw_ptrs, acc.to(dW_ptr.dtype.element_ty), mask=k_mask[:, None] & n_mask[None, :])


@triton.jit
def moe_build_blocks_kernel(
    sorted_toks_ptr,
    sorted_slots_ptr,
    exp_starts_ptr,
    counts_ptr,
    block_starts_ptr,
    blocks_per_exp_ptr,
    padded_toks_ptr,
    padded_slots_ptr,
    block_expert_ptr,
    BLOCK_M: tl.constexpr,
):
    """%100 GPU routing block builder (sıfır CPU-GPU sync, CUDA Graph uyumlu)."""
    e = tl.program_id(0)
    s = tl.load(exp_starts_ptr + e)
    c = tl.load(counts_ptr + e)
    bs = tl.load(block_starts_ptr + e)
    nb = tl.load(blocks_per_exp_ptr + e)

    offs = tl.arange(0, BLOCK_M)
    for b in range(0, nb):
        tl.store(block_expert_ptr + bs + b, e)
        local_offs = b * BLOCK_M + offs
        mask = local_offs < c
        tok = tl.load(sorted_toks_ptr + s + local_offs, mask=mask, other=-1)
        slot = tl.load(sorted_slots_ptr + s + local_offs, mask=mask, other=-1)
        dst_offs = (bs + b) * BLOCK_M + offs
        tl.store(padded_toks_ptr + dst_offs, tok, mask=mask)
        tl.store(padded_slots_ptr + dst_offs, slot, mask=mask)


def prepare_moe_routing(topk_ids: torch.Tensor, num_experts: int, block_m: int = 64):
    N, K = topk_ids.shape
    dev = topk_ids.device
    flat_experts = topk_ids.reshape(-1)
    flat_slots = torch.arange(N * K, device=dev, dtype=torch.int32)
    flat_toks = torch.arange(N, device=dev, dtype=torch.int32).unsqueeze(1).expand(N, K).reshape(-1)

    order = torch.argsort(flat_experts, stable=True)
    sorted_toks = flat_toks[order]
    sorted_slots = flat_slots[order]

    # bincount CUDA'da gizli max().item() sync'i tetikler; scatter_add_ tamamen sync-sizdir!
    counts = torch.zeros(num_experts, device=dev, dtype=torch.int32)
    ones = torch.ones(flat_experts.numel(), device=dev, dtype=torch.int32)
    counts.scatter_add_(0, flat_experts.to(torch.int64), ones)

    exp_ends = torch.cumsum(counts, dim=0, dtype=torch.int32)
    exp_starts = exp_ends - counts

    blocks_per_exp = (counts + block_m - 1) // block_m
    block_ends = torch.cumsum(blocks_per_exp, dim=0, dtype=torch.int32)
    block_starts = block_ends - blocks_per_exp

    # Matematiksel sıkı üst sınır (GPU okuma yok -> 0 sync!)
    max_blocks = (N * K + num_experts * (block_m - 1)) // block_m

    padded_toks = torch.full((max_blocks * block_m,), -1, device=dev, dtype=torch.int32)
    padded_slots = torch.full((max_blocks * block_m,), -1, device=dev, dtype=torch.int32)
    block_expert_ids = torch.full((max_blocks,), -1, device=dev, dtype=torch.int32)

    moe_build_blocks_kernel[(num_experts,)](
        sorted_toks, sorted_slots,
        exp_starts, counts,
        block_starts, blocks_per_exp,
        padded_toks, padded_slots, block_expert_ids,
        BLOCK_M=block_m,
    )

    return (sorted_toks, sorted_slots, exp_starts, exp_ends,
            padded_toks, padded_slots, block_expert_ids, max_blocks)


class TritonSparseMoEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, W1, W2, topk_ids, topk_weights, detach_input: bool):
        N, D = X.shape
        E, _, H = W1.shape
        K = topk_ids.shape[1]
        block_m = 64

        routing = prepare_moe_routing(topk_ids, E, block_m=block_m)
        (sorted_toks, sorted_slots, exp_starts, exp_ends,
         padded_toks, padded_slots, block_expert_ids, num_m_blocks) = routing

        # Eğitim yolu: z1 kaydedilir, h Layer 2 sonrası silinir
        h = torch.empty((N * K, H), device=X.device, dtype=X.dtype)
        z1 = torch.empty((N * K, H), device=X.device, dtype=X.dtype)
        grid1 = lambda meta: (num_m_blocks * triton.cdiv(H, meta["BLOCK_N"]),)
        sparse_moe_gemm_kernel[grid1](
            X, W1, h, z1,
            padded_toks, padded_slots, block_expert_ids,
            num_m_blocks, D, H,
            X.stride(0), X.stride(1),
            W1.stride(0), W1.stride(1), W1.stride(2),
            h.stride(0), h.stride(1),
            z1.stride(0), z1.stride(1),
            FUSE_MODE=1, BLOCK_M=block_m,
        )

        y_slots = torch.empty((N * K, D), device=X.device, dtype=X.dtype)
        grid2 = lambda meta: (num_m_blocks * triton.cdiv(D, meta["BLOCK_N"]),)
        sparse_moe_gemm_kernel[grid2](
            h, W2, y_slots, h,
            padded_slots, padded_slots, block_expert_ids,
            num_m_blocks, H, D,
            h.stride(0), h.stride(1),
            W2.stride(0), W2.stride(1), W2.stride(2),
            y_slots.stride(0), y_slots.stride(1),
            0, 0,
            FUSE_MODE=0, BLOCK_M=block_m,
        )
        del h

        out = (y_slots.view(N, K, D) * topk_weights.unsqueeze(-1)).sum(dim=1)

        ctx.save_for_backward(
            X, W1, W2, topk_weights, z1, y_slots,
            sorted_toks, sorted_slots, exp_starts, exp_ends,
            padded_toks, padded_slots, block_expert_ids
        )
        ctx.meta = (N, D, H, E, K, num_m_blocks, block_m, detach_input)
        return out

    @staticmethod
    def backward(ctx, dOut):
        (X, W1, W2, topk_weights, z1, y_slots,
         sorted_toks, sorted_slots, exp_starts, exp_ends,
         padded_toks, padded_slots, block_expert_ids) = ctx.saved_tensors
        N, D, H, E, K, num_m_blocks, block_m, detach_input = ctx.meta

        dOut = dOut.contiguous()
        d_topk_weights = (dOut.unsqueeze(1) * y_slots.view(N, K, D)).sum(dim=-1)
        d_y_slots = (dOut.unsqueeze(1) * topk_weights.unsqueeze(-1)).reshape(N * K, D).contiguous()

        # dW2 = silu(z1)^T @ d_y_slots (silu(z1) register'da yeniden hesaplanır, ekstra VRAM yok!)
        dW2 = torch.empty_like(W2)
        grid_dw2 = lambda meta: (E, triton.cdiv(H, meta["BLOCK_K"]), triton.cdiv(D, meta["BLOCK_N"]))
        sparse_moe_dw_kernel[grid_dw2](
            z1, d_y_slots, dW2,
            sorted_slots, sorted_slots, exp_starts, exp_ends,
            H, D,
            z1.stride(0), z1.stride(1),
            d_y_slots.stride(0), d_y_slots.stride(1),
            dW2.stride(0), dW2.stride(1), dW2.stride(2),
            APPLY_SILU_A=True,
        )

        # d_z1 = (d_y_slots @ W2^T) * silu'(z1)
        d_z1 = torch.empty((N * K, H), device=X.device, dtype=X.dtype)
        W2_t = W2.transpose(1, 2)
        grid_dz1 = lambda meta: (num_m_blocks * triton.cdiv(H, meta["BLOCK_N"]),)
        sparse_moe_gemm_kernel[grid_dz1](
            d_y_slots, W2_t, d_z1, z1,
            padded_slots, padded_slots, block_expert_ids,
            num_m_blocks, D, H,
            d_y_slots.stride(0), d_y_slots.stride(1),
            W2_t.stride(0), W2_t.stride(1), W2_t.stride(2),
            d_z1.stride(0), d_z1.stride(1),
            z1.stride(0), z1.stride(1),
            FUSE_MODE=2, BLOCK_M=block_m,
        )

        # dW1 = X^T @ d_z1
        dW1 = torch.empty_like(W1)
        grid_dw1 = lambda meta: (E, triton.cdiv(D, meta["BLOCK_K"]), triton.cdiv(H, meta["BLOCK_N"]))
        sparse_moe_dw_kernel[grid_dw1](
            X, d_z1, dW1,
            sorted_toks, sorted_slots, exp_starts, exp_ends,
            D, H,
            X.stride(0), X.stride(1),
            d_z1.stride(0), d_z1.stride(1),
            dW1.stride(0), dW1.stride(1), dW1.stride(2),
            APPLY_SILU_A=False,
        )

        if detach_input or not ctx.needs_input_grad[0]:
            dX = None
        else:
            dX_slots = torch.empty((N * K, D), device=X.device, dtype=X.dtype)
            W1_t = W1.transpose(1, 2)
            grid_dx = lambda meta: (num_m_blocks * triton.cdiv(D, meta["BLOCK_N"]),)
            sparse_moe_gemm_kernel[grid_dx](
                d_z1, W1_t, dX_slots, d_z1,
                padded_slots, padded_slots, block_expert_ids,
                num_m_blocks, H, D,
                d_z1.stride(0), d_z1.stride(1),
                W1_t.stride(0), W1_t.stride(1), W1_t.stride(2),
                dX_slots.stride(0), dX_slots.stride(1),
                0, 0,
                FUSE_MODE=0, BLOCK_M=block_m,
            )
            dX = dX_slots.view(N, K, D).sum(dim=1)

        return dX, dW1, dW2, None, d_topk_weights, None


def triton_sparse_moe(X, W1, W2, topk_ids, topk_weights, detach_input=True):
    if not X.is_cuda:
        N, D = X.shape
        E = W1.shape[0]
        K = topk_ids.shape[1]
        Xin = X.detach() if detach_input else X
        out_slots = X.new_zeros((N, K, D))
        for k in range(K):
            for e in range(E):
                mask = topk_ids[:, k] == e
                if mask.any():
                    h = torch.nn.functional.silu(Xin[mask] @ W1[e])
                    out_slots[mask, k] = h @ W2[e]
        return (out_slots * topk_weights.unsqueeze(-1)).sum(dim=1)
    # Inference / no_grad modunda autograd grafiği ve z1 VRAM'i hiç ayrılmaz (FUSE_MODE=3)!
    if not torch.is_grad_enabled() or not any(t.requires_grad for t in (X, W1, W2, topk_weights)):
        N, D = X.shape
        E, _, H = W1.shape
        K = topk_ids.shape[1]
        block_m = 64
        (_, _, _, _, padded_toks, padded_slots, block_expert_ids, num_m_blocks) = prepare_moe_routing(
            topk_ids, E, block_m=block_m
        )
        h = torch.empty((N * K, H), device=X.device, dtype=X.dtype)
        grid1 = lambda meta: (num_m_blocks * triton.cdiv(H, meta["BLOCK_N"]),)
        sparse_moe_gemm_kernel[grid1](
            X, W1, h, h,
            padded_toks, padded_slots, block_expert_ids,
            num_m_blocks, D, H,
            X.stride(0), X.stride(1),
            W1.stride(0), W1.stride(1), W1.stride(2),
            h.stride(0), h.stride(1),
            0, 0,
            FUSE_MODE=3, BLOCK_M=block_m,
        )
        y_slots = torch.empty((N * K, D), device=X.device, dtype=X.dtype)
        grid2 = lambda meta: (num_m_blocks * triton.cdiv(D, meta["BLOCK_N"]),)
        sparse_moe_gemm_kernel[grid2](
            h, W2, y_slots, h,
            padded_slots, padded_slots, block_expert_ids,
            num_m_blocks, H, D,
            h.stride(0), h.stride(1),
            W2.stride(0), W2.stride(1), W2.stride(2),
            y_slots.stride(0), y_slots.stride(1),
            0, 0,
            FUSE_MODE=0, BLOCK_M=block_m,
        )
        return (y_slots.view(N, K, D) * topk_weights.unsqueeze(-1)).sum(dim=1)
    return TritonSparseMoEFunction.apply(X, W1, W2, topk_ids, topk_weights, detach_input)


# =========================================================
# 2. TRITON KERNELS: Fused Gated ShortConv (k=7, Causal, Autotuned)
#    VRAM Optimizasyonu: Forward'da ara `conv` tensörü VRAM'e YAZILMAZ!
#    Backward'da `conv` register içinde yeniden hesaplanır (0 ekstra aktivasyon VRAM!).
# =========================================================
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_S": 32, "BLOCK_D": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 64, "BLOCK_D": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 32, "BLOCK_D": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 64, "BLOCK_D": 128}, num_warps=8, num_stages=3),
    ],
    key=["D", "K_SIZE"],
)
@triton.jit
def gated_shortconv_fwd_kernel(
    X_ptr, Gate_ptr, W_ptr, Y_ptr,
    B, S, D,
    stride_xb, stride_xs, stride_xd,
    stride_wd, stride_wk,
    K_SIZE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_d = tl.program_id(2)

    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    s_mask = offs_s < S
    d_mask = offs_d < D

    base_b = pid_b * stride_xb
    acc = tl.zeros((BLOCK_S, BLOCK_D), dtype=tl.float32)

    for j in tl.static_range(K_SIZE):
        t_idx = offs_s - j
        valid = (t_idx >= 0) & s_mask
        x_ptrs = X_ptr + base_b + t_idx[:, None] * stride_xs + offs_d[None, :] * stride_xd
        x_val = tl.load(x_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        w_val = tl.load(W_ptr + offs_d * stride_wd + j * stride_wk, mask=d_mask, other=0.0).to(tl.float32)
        acc += x_val * w_val[None, :]

    out_mask = s_mask[:, None] & d_mask[None, :]
    out_offs = base_b + offs_s[:, None] * stride_xs + offs_d[None, :] * stride_xd

    g_val = tl.load(Gate_ptr + out_offs, mask=out_mask, other=0.0).to(tl.float32)
    y_val = acc * (g_val * tl.sigmoid(g_val))
    tl.store(Y_ptr + out_offs, y_val.to(Y_ptr.dtype.element_ty), mask=out_mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_S": 32, "BLOCK_D": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 64, "BLOCK_D": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 32, "BLOCK_D": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 64, "BLOCK_D": 128}, num_warps=8, num_stages=3),
    ],
    key=["D", "K_SIZE"],
)
@triton.jit
def gated_shortconv_bwd_dconv_dgate_recomp_kernel(
    X_ptr, Gate_ptr, W_ptr, dY_ptr, dConv_ptr, dGate_ptr,
    B, S, D,
    stride_xb, stride_xs, stride_xd,
    stride_wd, stride_wk,
    K_SIZE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """conv'u VRAM'de tutmadan register'da yeniden hesaplayıp dConv ve dGate üretir!"""
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_d = tl.program_id(2)

    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    s_mask = offs_s < S
    d_mask = offs_d < D

    base_b = pid_b * stride_xb
    conv = tl.zeros((BLOCK_S, BLOCK_D), dtype=tl.float32)

    for j in tl.static_range(K_SIZE):
        t_idx = offs_s - j
        valid = (t_idx >= 0) & s_mask
        x_ptrs = X_ptr + base_b + t_idx[:, None] * stride_xs + offs_d[None, :] * stride_xd
        x_val = tl.load(x_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        w_val = tl.load(W_ptr + offs_d * stride_wd + j * stride_wk, mask=d_mask, other=0.0).to(tl.float32)
        conv += x_val * w_val[None, :]

    out_mask = s_mask[:, None] & d_mask[None, :]
    out_offs = base_b + offs_s[:, None] * stride_xs + offs_d[None, :] * stride_xd

    dy = tl.load(dY_ptr + out_offs, mask=out_mask, other=0.0).to(tl.float32)
    g = tl.load(Gate_ptr + out_offs, mask=out_mask, other=0.0).to(tl.float32)

    sig = tl.sigmoid(g)
    g_silu = g * sig
    g_silu_grad = sig * (1.0 + g * (1.0 - sig))

    tl.store(dConv_ptr + out_offs, (dy * g_silu).to(dConv_ptr.dtype.element_ty), mask=out_mask)
    tl.store(dGate_ptr + out_offs, (dy * conv * g_silu_grad).to(dGate_ptr.dtype.element_ty), mask=out_mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_S": 32, "BLOCK_D": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 64, "BLOCK_D": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 32, "BLOCK_D": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 64, "BLOCK_D": 128}, num_warps=8, num_stages=3),
    ],
    key=["D", "K_SIZE"],
)
@triton.jit
def gated_shortconv_bwd_dx_kernel(
    dConv_ptr, W_ptr, dX_ptr,
    B, S, D,
    stride_xb, stride_xs, stride_xd,
    stride_wd, stride_wk,
    K_SIZE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_d = tl.program_id(2)

    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    s_mask = offs_s < S
    d_mask = offs_d < D

    base_b = pid_b * stride_xb
    acc = tl.zeros((BLOCK_S, BLOCK_D), dtype=tl.float32)

    for j in tl.static_range(K_SIZE):
        t_idx = offs_s + j
        valid = (t_idx < S) & s_mask
        dc_ptrs = dConv_ptr + base_b + t_idx[:, None] * stride_xs + offs_d[None, :] * stride_xd
        dc_val = tl.load(dc_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        w_val = tl.load(W_ptr + offs_d * stride_wd + j * stride_wk, mask=d_mask, other=0.0).to(tl.float32)
        acc += dc_val * w_val[None, :]

    out_offs = base_b + offs_s[:, None] * stride_xs + offs_d[None, :] * stride_xd
    tl.store(dX_ptr + out_offs, acc.to(dX_ptr.dtype.element_ty), mask=s_mask[:, None] & d_mask[None, :])


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_S": 32, "BLOCK_D": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 64, "BLOCK_D": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 64, "BLOCK_D": 128}, num_warps=8, num_stages=2),
    ],
    key=["D"],
)
@triton.jit
def gated_shortconv_bwd_dw_kernel(
    X_ptr, dConv_ptr, dW_ptr,
    B, S, D,
    stride_xb, stride_xs, stride_xd,
    stride_wd, stride_wk,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Tiled DRAM-coalesced dW indirgemesi (sıfır atomic_add, ekstra ara bellek yok!)."""
    pid_d = tl.program_id(0)
    j = tl.program_id(1)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for b in range(B):
        base_b = b * stride_xb
        for t0 in range(j, S, BLOCK_S):
            t_idx = t0 + tl.arange(0, BLOCK_S)
            t_mask = t_idx < S
            m2d = t_mask[:, None] & d_mask[None, :]
            x_tile = tl.load(
                X_ptr + base_b + (t_idx - j)[:, None] * stride_xs + offs_d[None, :] * stride_xd,
                mask=m2d, other=0.0,
            ).to(tl.float32)
            dc_tile = tl.load(
                dConv_ptr + base_b + t_idx[:, None] * stride_xs + offs_d[None, :] * stride_xd,
                mask=m2d, other=0.0,
            ).to(tl.float32)
            acc += tl.sum(x_tile * dc_tile, axis=0)

    tl.store(dW_ptr + offs_d * stride_wd + j * stride_wk, acc.to(dW_ptr.dtype.element_ty), mask=d_mask)


class TritonGatedShortConvFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, w):
        x = x.contiguous()
        gate = gate.contiguous()
        w = w.contiguous()
        B, S, D = x.shape
        K = w.shape[1]

        y = torch.empty_like(x)
        grid = lambda meta: (B, triton.cdiv(S, meta["BLOCK_S"]), triton.cdiv(D, meta["BLOCK_D"]))
        gated_shortconv_fwd_kernel[grid](
            x, gate, w, y,
            B, S, D,
            x.stride(0), x.stride(1), x.stride(2),
            w.stride(0), w.stride(1),
            K_SIZE=K,
        )
        # Ara `conv` tensörü saklanmaz -> %50 aktivasyon VRAM tasarrufu!
        ctx.save_for_backward(x, gate, w)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, gate, w = ctx.saved_tensors
        dy = dy.contiguous()
        B, S, D = x.shape
        K = w.shape[1]

        dconv = torch.empty_like(x)
        dgate = torch.empty_like(gate)
        grid_dg = lambda meta: (B, triton.cdiv(S, meta["BLOCK_S"]), triton.cdiv(D, meta["BLOCK_D"]))
        gated_shortconv_bwd_dconv_dgate_recomp_kernel[grid_dg](
            x, gate, w, dy, dconv, dgate,
            B, S, D,
            x.stride(0), x.stride(1), x.stride(2),
            w.stride(0), w.stride(1),
            K_SIZE=K,
        )

        dx = torch.empty_like(x)
        grid_dx = lambda meta: (B, triton.cdiv(S, meta["BLOCK_S"]), triton.cdiv(D, meta["BLOCK_D"]))
        gated_shortconv_bwd_dx_kernel[grid_dx](
            dconv, w, dx,
            B, S, D,
            dconv.stride(0), dconv.stride(1), dconv.stride(2),
            w.stride(0), w.stride(1),
            K_SIZE=K,
        )

        dw = torch.empty_like(w)
        grid_dw = lambda meta: (triton.cdiv(D, meta["BLOCK_D"]), K)
        gated_shortconv_bwd_dw_kernel[grid_dw](
            x, dconv, dw,
            B, S, D,
            x.stride(0), x.stride(1), x.stride(2),
            dw.stride(0), dw.stride(1),
        )
        return dx, dgate, dw


def triton_gated_shortconv(x, gate, w):
    if not x.is_cuda:
        K = w.size(1)
        x_pad = torch.nn.functional.pad(x.float().transpose(1, 2), (K - 1, 0))
        c = torch.nn.functional.conv1d(x_pad, w.float().flip(1).unsqueeze(1), groups=x.size(2)).transpose(1, 2)
        return (c * torch.nn.functional.silu(gate.float())).to(x.dtype)
    return TritonGatedShortConvFunction.apply(x, gate, w)


# =========================================================
# 2b. TRITON KERNELS: H-Net Causal EMA Smoothing Scan (Autotuned)
#     - Fwd: o_bar[0] = o[0], o_bar[m] = P[m]*o[m] + (1-P[m])*o_bar[m-1] (FP32)
#     - Bwd: Adjoint r[m] = dOut[m] + (1-P[m+1])*r[m+1], dX[0]=r[0], dP[0]=0
# =========================================================
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_D": 32}, num_warps=2),
        triton.Config({"BLOCK_D": 64}, num_warps=4),
        triton.Config({"BLOCK_D": 128}, num_warps=4),
        triton.Config({"BLOCK_D": 256}, num_warps=8),
    ],
    key=["D"],
)
@triton.jit
def causal_ema_scan_fwd_kernel(
    X_ptr, P_ptr, Out_ptr,
    B, M, D,
    stride_xb, stride_xm, stride_xd,
    stride_pb, stride_pm,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    if M <= 0:
        return

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    base_b = pid_b * stride_xb
    base_pb = pid_b * stride_pb

    state = tl.load(X_ptr + base_b + offs_d * stride_xd, mask=d_mask, other=0.0).to(tl.float32)
    tl.store(Out_ptr + base_b + offs_d * stride_xd, state.to(Out_ptr.dtype.element_ty), mask=d_mask)

    for m in range(1, M):
        pm = tl.load(P_ptr + base_pb + m * stride_pm).to(tl.float32)
        xm = tl.load(X_ptr + base_b + m * stride_xm + offs_d * stride_xd, mask=d_mask, other=0.0).to(tl.float32)
        state = pm * xm + (1.0 - pm) * state
        tl.store(
            Out_ptr + base_b + m * stride_xm + offs_d * stride_xd,
            state.to(Out_ptr.dtype.element_ty),
            mask=d_mask,
        )


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_D": 32}, num_warps=2),
        triton.Config({"BLOCK_D": 64}, num_warps=4),
        triton.Config({"BLOCK_D": 128}, num_warps=4),
        triton.Config({"BLOCK_D": 256}, num_warps=8),
    ],
    key=["D"],
    reset_to_zero=["dP_part_ptr"],
)
@triton.jit
def causal_ema_scan_bwd_kernel(
    X_ptr, P_ptr, Out_ptr, dOut_ptr, dX_ptr, dP_part_ptr,
    B, M, D,
    stride_xb, stride_xm, stride_xd,
    stride_pb, stride_pm,
    stride_dpb, stride_dpd, stride_dpm,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    if M <= 0:
        return

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    base_b = pid_b * stride_xb
    base_pb = pid_b * stride_pb
    base_dp = pid_b * stride_dpb + pid_d * stride_dpd

    r = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for step in range(0, M - 1):
        m = M - 1 - step
        dy = tl.load(
            dOut_ptr + base_b + m * stride_xm + offs_d * stride_xd,
            mask=d_mask, other=0.0,
        ).to(tl.float32)
        r = r + dy

        pm = tl.load(P_ptr + base_pb + m * stride_pm).to(tl.float32)
        xm = tl.load(
            X_ptr + base_b + m * stride_xm + offs_d * stride_xd,
            mask=d_mask, other=0.0,
        ).to(tl.float32)
        y_prev = tl.load(
            Out_ptr + base_b + (m - 1) * stride_xm + offs_d * stride_xd,
            mask=d_mask, other=0.0,
        ).to(tl.float32)

        tl.store(
            dX_ptr + base_b + m * stride_xm + offs_d * stride_xd,
            (pm * r).to(dX_ptr.dtype.element_ty),
            mask=d_mask,
        )
        dp_val = tl.sum(r * (xm - y_prev), axis=0)
        tl.store(dP_part_ptr + base_dp + m * stride_dpm, dp_val)
        r = (1.0 - pm) * r

    dy0 = tl.load(dOut_ptr + base_b + offs_d * stride_xd, mask=d_mask, other=0.0).to(tl.float32)
    r = r + dy0
    tl.store(dX_ptr + base_b + offs_d * stride_xd, r.to(dX_ptr.dtype.element_ty), mask=d_mask)
    tl.store(dP_part_ptr + base_dp, tl.zeros((), dtype=tl.float32))


class TritonCausalEMAScanFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, p: torch.Tensor):
        x = x.contiguous()
        p = p.contiguous()
        B, M, D = x.shape
        out = torch.empty_like(x)
        grid = lambda meta: (B, triton.cdiv(D, meta["BLOCK_D"]))
        causal_ema_scan_fwd_kernel[grid](
            x, p, out,
            B, M, D,
            x.stride(0), x.stride(1), x.stride(2),
            p.stride(0), p.stride(1),
        )
        ctx.save_for_backward(x, p, out)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        x, p, out = ctx.saved_tensors
        dout = dout.contiguous()
        B, M, D = x.shape
        dx = torch.empty_like(x)
        max_d_blocks = triton.cdiv(D, 32)
        dp_part = torch.zeros((B, max_d_blocks, M), device=x.device, dtype=torch.float32)
        grid = lambda meta: (B, triton.cdiv(D, meta["BLOCK_D"]))
        causal_ema_scan_bwd_kernel[grid](
            x, p, out, dout, dx, dp_part,
            B, M, D,
            x.stride(0), x.stride(1), x.stride(2),
            p.stride(0), p.stride(1),
            dp_part.stride(0), dp_part.stride(1), dp_part.stride(2),
        )
        dp = dp_part.sum(dim=1).to(p.dtype)
        return dx, dp


def triton_causal_ema_scan(x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """
    H-Net Smoothing Module nedensel EMA taraması (FP32 dahili akümülatör):
      o_bar[0] = x[0], o_bar[m] = p[m] * x[m] + (1 - p[m]) * o_bar[m-1]
    """
    assert x.ndim == 3, f"x shape (B, M, D) olmalı, gelen: {x.shape}"
    if p.ndim == 3 and p.size(-1) == 1:
        p = p.squeeze(-1)
    assert p.shape == x.shape[:2], f"p shape {x.shape[:2]} olmalı, gelen: {p.shape}"

    if not x.is_cuda:
        B, M, D = x.shape
        if M == 0:
            return x.clone()
        xf = x.float()
        pf = p.float().unsqueeze(-1)
        outs = [xf[:, 0, :]]
        cur = xf[:, 0, :]
        for m in range(1, M):
            cur = pf[:, m, :] * xf[:, m, :] + (1.0 - pf[:, m, :]) * cur
            outs.append(cur)
        return torch.stack(outs, dim=1).to(x.dtype)

    return TritonCausalEMAScanFunction.apply(x, p.float())


# =========================================================
# 3. TRITON KERNEL: Blockwise FP4 (E2M1, Block=16) + STE (Autotuned)
# =========================================================
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_GROUPS": 16}, num_warps=4),
        triton.Config({"BLOCK_GROUPS": 32}, num_warps=4),
        triton.Config({"BLOCK_GROUPS": 64}, num_warps=8),
        triton.Config({"BLOCK_GROUPS": 128}, num_warps=8),
    ],
    key=["n_elements"],
)
@triton.jit
def fp4_e2m1_fakequant_kernel(
    X_ptr, Out_ptr,
    n_elements,
    BLOCK_GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_g = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
    offs_q = tl.arange(0, GROUP_SIZE)
    offs = offs_g[:, None] * GROUP_SIZE + offs_q[None, :]
    mask = offs < n_elements

    x = tl.load(X_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    abs_x = tl.abs(x)

    amax = tl.max(abs_x, axis=1)[:, None]
    scale = tl.maximum(amax / 6.0, 1e-8).to(tl.bfloat16).to(tl.float32)
    ax = abs_x / scale

    q = tl.where(ax <= 0.25, 0.0,
        tl.where(ax <= 0.75, 0.5,
        tl.where(ax <= 1.25, 1.0,
        tl.where(ax <= 1.75, 1.5,
        tl.where(ax <= 2.50, 2.0,
        tl.where(ax <= 3.50, 3.0,
        tl.where(ax <= 5.00, 4.0, 6.0)))))))

    out = tl.where(x < 0.0, -q, q) * scale
    tl.store(Out_ptr + offs, out.to(Out_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")


class TritonFP4FakeQuantFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor):
        x_c = x.contiguous()
        out = torch.empty_like(x_c)
        n = x_c.numel()
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_GROUPS"] * 16),)
        fp4_e2m1_fakequant_kernel[grid](x_c, out, n, GROUP_SIZE=16)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out


def triton_fp4_fakequant(x: torch.Tensor) -> torch.Tensor:
    return TritonFP4FakeQuantFunction.apply(x)


# =========================================================
# 4. TRITON KERNEL: BF16 Master Weight + Stochastic Rounding AdamW
#    - Autotuned BLOCK_SIZE / num_warps
#    - Streaming eviction_policy="evict_first" (L2 cache kirletmez!)
#    - Opsiyonel BF16-SR momentum (m): Optimizer VRAM & DRAM trafiği %25 azalır!
# =========================================================
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 512}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=8),
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=8),
    ],
    key=["n_elements", "USE_SR", "M_IS_BF16"],
    restore_value=["P_ptr", "M_ptr", "V_ptr"],
)
@triton.jit
def bf16_sr_adamw_kernel(
    P_ptr, G_ptr, M_ptr, V_ptr,
    lr_ptr, bc1_ptr, bc2_ptr, step_ptr,
    n_elements,
    beta1, beta2, eps, wd,
    param_seed_off,
    USE_SR: tl.constexpr,
    M_IS_BF16: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    lr = tl.load(lr_ptr)
    bc1 = tl.load(bc1_ptr)
    bc2 = tl.load(bc2_ptr)
    step_val = tl.load(step_ptr)
    seed = (step_val * 1000003 + param_seed_off) & 0x7FFFFFFF

    p = tl.load(P_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    g = tl.load(G_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    m = tl.load(M_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    v = tl.load(V_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * g * g
    m_hat = m / bc1
    v_hat = v / bc2
    p_new = p * (1.0 - lr * wd) - lr * m_hat / (tl.sqrt(v_hat) + eps)

    # Momentum m: BF16 seçiliyse SR ile yaz (DRAM bant genişliği kazancı)
    if M_IS_BF16:
        if USE_SR:
            mbits = m.to(tl.uint32, bitcast=True)
            mfin = (mbits & 0x7F800000) != 0x7F800000
            mrand = tl.randint(seed ^ 0x5A5A5A5A, offs).to(tl.uint32) & 0x0000FFFF
            m_bf16 = tl.where(mfin, (mbits + mrand) & 0xFFFF0000, mbits).to(tl.float32, bitcast=True).to(tl.bfloat16)
        else:
            m_bf16 = m.to(tl.bfloat16)
        tl.store(M_ptr + offs, m_bf16, mask=mask, eviction_policy="evict_first")
    else:
        tl.store(M_ptr + offs, m, mask=mask, eviction_policy="evict_first")

    tl.store(V_ptr + offs, v, mask=mask, eviction_policy="evict_first")

    if USE_SR:
        bits = p_new.to(tl.uint32, bitcast=True)
        is_finite = (bits & 0x7F800000) != 0x7F800000
        rand16 = tl.randint(seed, offs).to(tl.uint32) & 0x0000FFFF
        sr_bits = (bits + rand16) & 0xFFFF0000
        final_bits = tl.where(is_finite, sr_bits, bits)
        p_bf16 = final_bits.to(tl.float32, bitcast=True).to(tl.bfloat16)
    else:
        p_bf16 = p_new.to(tl.bfloat16)

    tl.store(P_ptr + offs, p_bf16, mask=mask, eviction_policy="evict_first")


class BF16SRAdamW(torch.optim.Optimizer):
    """
    Saf BF16 Master Weight AdamW + Triton Bit-Seviyesi Stochastic Rounding (CUDA Graph uyumlu!).
    - Master weight: BF16 (2 B/param)
    - Momentum m: varsayılan BF16+SR (2 B/param -> DRAM/VRAM tasarrufu!)
    - Varyans v: FP32 (4 B/param -> sayısal kararlılık)
    """
    def __init__(self, params, lr=3e-3, betas=(0.9, 0.95), eps=1e-8,
                 weight_decay=1e-2, use_sr=True, m_dtype=torch.bfloat16):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.use_sr = use_sr
        self.m_dtype = m_dtype
        self._step_count = 0
        self._graph_mode = False
        self._lr_t = None
        self._b1_pow = None
        self._b2_pow = None
        self._bc1_t = None
        self._bc2_t = None
        self._step_t = None

    def _ensure_gpu_scalars(self, device: torch.device):
        if self._lr_t is None:
            init_lr = float(self.param_groups[0]["lr"])
            self._lr_t = torch.tensor(init_lr, dtype=torch.float32, device=device)
            self._b1_pow = torch.tensor(1.0, dtype=torch.float32, device=device)
            self._b2_pow = torch.tensor(1.0, dtype=torch.float32, device=device)
            self._bc1_t = torch.tensor(1.0, dtype=torch.float32, device=device)
            self._bc2_t = torch.tensor(1.0, dtype=torch.float32, device=device)
            self._step_t = torch.tensor(0, dtype=torch.int32, device=device)

    @torch.no_grad()
    def step(self):
        self._step_count += 1
        m_is_bf16 = (self.m_dtype == torch.bfloat16)
        scalars_updated = False
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]

            for p_idx, p in enumerate(group["params"]):
                if p.grad is None:
                    continue
                assert p.dtype == torch.bfloat16, f"BF16 master weight bekleniyordu, gelen: {p.dtype}"
                if not scalars_updated:
                    self._ensure_gpu_scalars(p.device)
                    self._step_t.add_(1)
                    self._b1_pow.mul_(beta1)
                    self._b2_pow.mul_(beta2)
                    self._bc1_t.fill_(1.0).sub_(self._b1_pow)
                    self._bc2_t.fill_(1.0).sub_(self._b2_pow)
                    if not self._graph_mode:
                        self._lr_t.fill_(lr)
                    scalars_updated = True

                g = p.grad.contiguous()
                state = self.state[p]
                if "m" not in state:
                    state["m"] = torch.zeros_like(p, dtype=self.m_dtype)
                    state["v"] = torch.zeros_like(p, dtype=torch.float32)

                m, v = state["m"], state["v"]
                n = p.numel()
                grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
                bf16_sr_adamw_kernel[grid](
                    p, g, m, v,
                    self._lr_t, self._bc1_t, self._bc2_t, self._step_t,
                    n,
                    beta1, beta2, eps, wd,
                    p_idx * 9176,
                    USE_SR=self.use_sr,
                    M_IS_BF16=m_is_bf16,
                )


# =========================================================
# 5. TRITON KERNEL: BF16 Master Weight + Stochastic Rounding Muon Hybrid
#    - 2D gizli ağırlıklar & 3D MoE uzmanları (E, D, H) için:
#      Batched BF16 Newton-Schulz (Tensor Core) + Triton SR güncelleme!
#    - Toplam bellek (Muon param): 2 B (BF16 weight) + 2 B (BF16-SR buf) = 4 B/param!
#    - Embedding / LM Head / Router / Norm / 1D için: BF16SRAdamW!
# =========================================================
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 512}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=8),
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=8),
    ],
    key=["n_elements", "USE_SR"],
    restore_value=["P_ptr"],
)
@triton.jit
def bf16_sr_muon_apply_kernel(
    P_ptr, U_ptr,
    lr_ptr, step_ptr,
    n_elements,
    rms_scale, wd,
    param_seed_off,
    USE_SR: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    lr = tl.load(lr_ptr)
    step_val = tl.load(step_ptr)
    decay_factor = 1.0 - lr * wd
    lr_scaled = lr * rms_scale
    seed = (step_val * 1000003 + param_seed_off) & 0x7FFFFFFF

    p = tl.load(P_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    u = tl.load(U_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    p_new = p * decay_factor - lr_scaled * u

    if USE_SR:
        bits = p_new.to(tl.uint32, bitcast=True)
        is_finite = (bits & 0x7F800000) != 0x7F800000
        rand16 = tl.randint(seed, offs).to(tl.uint32) & 0x0000FFFF
        sr_bits = (bits + rand16) & 0xFFFF0000
        p_bf16 = tl.where(is_finite, sr_bits, bits).to(tl.float32, bitcast=True).to(tl.bfloat16)
    else:
        p_bf16 = p_new.to(tl.bfloat16)

    tl.store(P_ptr + offs, p_bf16, mask=mask, eviction_policy="evict_first")


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """
    2D (M, N) veya 3D MoE (E, M, N) tensörler için BF16 Tensor Core Newton-Schulz.
    """
    assert G.ndim in (2, 3)
    a, b, c = (3.4445, -4.7750, 2.0315)
    is_2d = (G.ndim == 2)
    X = G.unsqueeze(0) if is_2d else G
    X = X.to(torch.bfloat16)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)
    # Her dilimi (uzmanı) kendi Frobenius normuyla normalize et
    norms = X.float().norm(dim=(-2, -1), keepdim=True).clamp(min=1e-7).to(torch.bfloat16)
    X = X / norms
    for _ in range(steps):
        A = torch.bmm(X, X.transpose(-2, -1))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    if transposed:
        X = X.transpose(-2, -1)
    return X.squeeze(0) if is_2d else X


def split_muon_adam_params(model: torch.nn.Module):
    """
    Muon + AdamW standart hibrit ayrımı:
    - Muon: 2D gizli ağırlıklar (emb/lm_head/router/chunk_router/head_gate/patch_pool hariç) + 3D MoE uzmanları (W1, W2).
    - AdamW: Embeddings, lm_head, router, chunk_router, küçük kapılar, conv_w, RMSNorm ve tüm 1D/skalerler.
    """
    adam_keywords = ("emb", "lm_head", "chunk_mtp_head", "router", "chunk_router", "head_gate", "patch_pool", "conv_w", "norm")
    muon_params, adam_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_excluded = any(kw in name for kw in adam_keywords)
        if not is_excluded and (p.ndim == 3 or (p.ndim == 2 and min(p.shape) >= 32)):
            muon_params.append(p)
        else:
            adam_params.append(p)
    return muon_params, adam_params


class BF16SRMuonHybrid(torch.optim.Optimizer):
    """
    Varsayılan Hibrit Optimizer (CUDA Graph uyumlu!):
    - Gizli 2D/3D matrisler: Muon (BF16 Newton-Schulz + Triton Bit-Seviyesi SR, 4 B/param!)
    - Embedding / LM Head / Router / 1D: BF16SRAdamW (8 B/param!)
    """
    def __init__(
        self,
        muon_params,
        adam_params,
        lr: float = 1e-2,
        momentum: float = 0.95,
        adam_lr: float = 2.5e-3,
        adam_betas=(0.9, 0.95),
        weight_decay: float = 1e-2,
        use_sr: bool = True,
        ns_steps: int = 5,
    ):
        self.muon_params = list(muon_params)
        self.adam_opt = BF16SRAdamW(
            adam_params, lr=adam_lr, betas=adam_betas, weight_decay=weight_decay, use_sr=use_sr
        )
        self.use_sr = use_sr
        self.ns_steps = ns_steps
        self._step_count = 0
        self._base_muon_lr = lr
        self._base_adam_lr = adam_lr
        self._graph_mode = False
        self._muon_lr_t = None
        self._step_t = None
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay)
        super().__init__(self.muon_params, defaults)

    def _ensure_gpu_scalars(self, device: torch.device):
        if self._muon_lr_t is None:
            init_lr = float(self.param_groups[0]["lr"])
            self._muon_lr_t = torch.tensor(init_lr, dtype=torch.float32, device=device)
            self._step_t = torch.tensor(0, dtype=torch.int32, device=device)

    def set_graph_mode(self, enabled: bool):
        self._graph_mode = enabled
        self.adam_opt._graph_mode = enabled

    def set_lr_scale(self, scale: float):
        """Warmup/Cosine çizelgesini hem Python float'a hem GPU scalar buffer'a (CUDA Graph için) yazar."""
        muon_lr = self._base_muon_lr * scale
        adam_lr = self._base_adam_lr * scale
        for g in self.param_groups:
            g["lr"] = muon_lr
        for g in self.adam_opt.param_groups:
            g["lr"] = adam_lr
        if self._muon_lr_t is not None:
            self._muon_lr_t.fill_(muon_lr)
        if self.adam_opt._lr_t is not None:
            self.adam_opt._lr_t.fill_(adam_lr)

    def zero_grad(self, set_to_none: bool = True):
        self.adam_opt.zero_grad(set_to_none=set_to_none)
        super().zero_grad(set_to_none=set_to_none)

    def rebuild_params(self, new_muon_params, new_adam_params):
        """Eğitim içi katlama sonrası yeni parametre listesini günceller; kalanların state'ini korur."""
        new_muon = list(new_muon_params)
        new_adam = list(new_adam_params)
        new_muon_set = set(new_muon)
        new_adam_set = set(new_adam)

        for p in list(self.state.keys()):
            if p not in new_muon_set:
                del self.state[p]
        for p in list(self.adam_opt.state.keys()):
            if p not in new_adam_set:
                del self.adam_opt.state[p]

        self.muon_params = new_muon
        self.param_groups[0]["params"] = new_muon
        self.adam_opt.param_groups[0]["params"] = new_adam

    @torch.no_grad()
    def step(self):
        self._step_count += 1
        self.adam_opt.step()

        scalars_updated = False
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]

            for p_idx, p in enumerate(group["params"]):
                if p.grad is None:
                    continue
                assert p.dtype == torch.bfloat16, f"BF16 master weight bekleniyordu, gelen: {p.dtype}"
                if not scalars_updated:
                    self._ensure_gpu_scalars(p.device)
                    self._step_t.add_(1)
                    if not self._graph_mode:
                        self._muon_lr_t.fill_(lr)
                    scalars_updated = True

                g = p.grad
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(p, dtype=torch.bfloat16)
                buf = state["buf"]

                # Momentum güncellemesi (FP32 ara hesap -> BF16 buf)
                buf_f32 = buf.float().mul_(beta).add_(g.float())
                buf.copy_(buf_f32.to(torch.bfloat16))
                # Nesterov lookahead
                g_nest = g.float() + beta * buf_f32

                # Batched BF16 Tensor Core Newton-Schulz (2D veya 3D MoE)
                update = zeropower_via_newtonschulz5(g_nest, steps=self.ns_steps).contiguous()

                # Moonlight / Muon RMS-uyumlu boyut ölçeklemesi
                rows, cols = p.shape[-2], p.shape[-1]
                rms_scale = 0.2 * math.sqrt(max(rows, cols))

                n = p.numel()
                grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
                bf16_sr_muon_apply_kernel[grid](
                    p, update,
                    self._muon_lr_t, self._step_t,
                    n,
                    rms_scale, wd,
                    p_idx * 9176 + 777,
                    USE_SR=self.use_sr,
                )
