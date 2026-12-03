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

        a_ptrs = A_ptr + a_ids[:, None] * stride_am + offs_k[None, :] * stride_ak
        a_tile = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)

        if APPLY_SILU_A:
            a_f32 = a_tile.to(tl.float32)
            a_tile = (a_f32 * tl.sigmoid(a_f32)).to(A_ptr.dtype.element_ty)

        b_ptrs = B_ptr + b_ids[:, None] * stride_bm + offs_n[None, :] * stride_bn
        b_tile = tl.load(b_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)

        acc = tl.dot(tl.trans(a_tile), b_tile, acc)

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


def prepare_moe_routing(topk_ids: torch.Tensor, num_experts: int, block_m: int = 64, has_trash: bool = False):
    N, K = topk_ids.shape
    dev = topk_ids.device
    flat_experts = topk_ids.reshape(-1)
    flat_slots = torch.arange(N * K, device=dev, dtype=torch.int32)
    flat_toks = torch.arange(N, device=dev, dtype=torch.int32).unsqueeze(1).expand(N, K).reshape(-1)

    order = torch.argsort(flat_experts, stable=True)
    sorted_toks = flat_toks[order]
    sorted_slots = flat_slots[order]

    # bincount CUDA'da gizli max().item() sync'i tetikler; scatter_add_ tamamen sync-sizdir!
    # has_trash=True iken indeks num_experts çöp kovasına gider ve gerçek bloklara eklenmez (sağ-pad skip!).
    counts = torch.zeros(num_experts + (1 if has_trash else 0), device=dev, dtype=torch.int32)
    ones = torch.ones(flat_experts.numel(), device=dev, dtype=torch.int32)
    counts.scatter_add_(0, flat_experts.to(torch.int64), ones)
    real_counts = counts[:num_experts]

    exp_ends = torch.cumsum(real_counts, dim=0, dtype=torch.int32)
    exp_starts = exp_ends - real_counts

    blocks_per_exp = (real_counts + block_m - 1) // block_m
    block_ends = torch.cumsum(blocks_per_exp, dim=0, dtype=torch.int32)
    block_starts = block_ends - blocks_per_exp

    # Matematiksel sıkı üst sınır (GPU okuma yok -> 0 sync!)
    max_blocks = (N * K + num_experts * (block_m - 1)) // block_m

    padded_toks = torch.full((max_blocks * block_m,), -1, device=dev, dtype=torch.int32)
    padded_slots = torch.full((max_blocks * block_m,), -1, device=dev, dtype=torch.int32)
    block_expert_ids = torch.full((max_blocks,), -1, device=dev, dtype=torch.int32)

    moe_build_blocks_kernel[(num_experts,)](
        sorted_toks, sorted_slots,
        exp_starts, real_counts,
        block_starts, blocks_per_exp,
        padded_toks, padded_slots, block_expert_ids,
        BLOCK_M=block_m,
    )

    return (sorted_toks, sorted_slots, exp_starts, exp_ends,
            padded_toks, padded_slots, block_expert_ids, max_blocks)


class TritonSparseMoEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, W1, W2, topk_ids, topk_weights, detach_input: bool, has_trash: bool = False):
        N, D = X.shape
        E, _, H = W1.shape
        K = topk_ids.shape[1]
        block_m = 64

        routing = prepare_moe_routing(topk_ids, E, block_m=block_m, has_trash=has_trash)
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

        # Sağ-pad atlandığında ziyaret edilmeyen çöp satırlarda NaN kalmaması için zeros kullan!
        y_slots = torch.zeros((N * K, D), device=X.device, dtype=X.dtype) if has_trash else torch.empty((N * K, D), device=X.device, dtype=X.dtype)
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
        ctx.meta = (N, D, H, E, K, num_m_blocks, block_m, detach_input, has_trash)
        return out

    @staticmethod
    def backward(ctx, dOut):
        (X, W1, W2, topk_weights, z1, y_slots,
         sorted_toks, sorted_slots, exp_starts, exp_ends,
         padded_toks, padded_slots, block_expert_ids) = ctx.saved_tensors
        N, D, H, E, K, num_m_blocks, block_m, detach_input, has_trash = ctx.meta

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
            dX_slots = torch.zeros((N * K, D), device=X.device, dtype=X.dtype) if has_trash else torch.empty((N * K, D), device=X.device, dtype=X.dtype)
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

        return dX, dW1, dW2, None, d_topk_weights, None, None


def triton_sparse_moe(X, W1, W2, topk_ids, topk_weights, detach_input=True, valid_mask=None):
    has_trash = valid_mask is not None
    if has_trash:
        N, K = topk_ids.shape
        E = W1.shape[0]
        vm = valid_mask.reshape(N)
        topk_ids = torch.where(vm.unsqueeze(-1), topk_ids, topk_ids.new_full((), E))
        topk_weights = torch.where(vm.unsqueeze(-1), topk_weights, torch.zeros_like(topk_weights))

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
            topk_ids, E, block_m=block_m, has_trash=has_trash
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
        y_slots = torch.zeros((N * K, D), device=X.device, dtype=X.dtype) if has_trash else torch.empty((N * K, D), device=X.device, dtype=X.dtype)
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
    return TritonSparseMoEFunction.apply(X, W1, W2, topk_ids, topk_weights, detach_input, has_trash)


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
    stride_gb, stride_gs, stride_gd,
    stride_yb, stride_ys, stride_yd,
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

    base_x = pid_b * stride_xb
    acc = tl.zeros((BLOCK_S, BLOCK_D), dtype=tl.float32)

    for j in tl.static_range(K_SIZE):
        t_idx = offs_s - j
        valid = (t_idx >= 0) & s_mask
        x_ptrs = X_ptr + base_x + t_idx[:, None] * stride_xs + offs_d[None, :] * stride_xd
        x_val = tl.load(x_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        w_val = tl.load(W_ptr + offs_d * stride_wd + j * stride_wk, mask=d_mask, other=0.0).to(tl.float32)
        acc += x_val * w_val[None, :]

    out_mask = s_mask[:, None] & d_mask[None, :]
    g_ptrs = Gate_ptr + pid_b * stride_gb + offs_s[:, None] * stride_gs + offs_d[None, :] * stride_gd
    g_val = tl.load(g_ptrs, mask=out_mask, other=0.0).to(tl.float32)
    y_val = acc * (g_val * tl.sigmoid(g_val))
    y_ptrs = Y_ptr + pid_b * stride_yb + offs_s[:, None] * stride_ys + offs_d[None, :] * stride_yd
    tl.store(y_ptrs, y_val.to(Y_ptr.dtype.element_ty), mask=out_mask)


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
    stride_gb, stride_gs, stride_gd,
    stride_dyb, stride_dys, stride_dyd,
    stride_ob, stride_os, stride_od,
    stride_wd, stride_wk,
    K_SIZE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """conv'u VRAM'de tutmadan ve sıfır-kopya strided x/gate okuyarak dConv ve dGate üretir!"""
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_d = tl.program_id(2)

    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    s_mask = offs_s < S
    d_mask = offs_d < D

    base_x = pid_b * stride_xb
    conv = tl.zeros((BLOCK_S, BLOCK_D), dtype=tl.float32)

    for j in tl.static_range(K_SIZE):
        t_idx = offs_s - j
        valid = (t_idx >= 0) & s_mask
        x_ptrs = X_ptr + base_x + t_idx[:, None] * stride_xs + offs_d[None, :] * stride_xd
        x_val = tl.load(x_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        w_val = tl.load(W_ptr + offs_d * stride_wd + j * stride_wk, mask=d_mask, other=0.0).to(tl.float32)
        conv += x_val * w_val[None, :]

    out_mask = s_mask[:, None] & d_mask[None, :]
    dy_offs = pid_b * stride_dyb + offs_s[:, None] * stride_dys + offs_d[None, :] * stride_dyd
    g_offs = pid_b * stride_gb + offs_s[:, None] * stride_gs + offs_d[None, :] * stride_gd
    out_offs = pid_b * stride_ob + offs_s[:, None] * stride_os + offs_d[None, :] * stride_od

    dy = tl.load(dY_ptr + dy_offs, mask=out_mask, other=0.0).to(tl.float32)
    g = tl.load(Gate_ptr + g_offs, mask=out_mask, other=0.0).to(tl.float32)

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
        triton.Config({"BLOCK_S": 64, "BLOCK_D": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 64, "BLOCK_D": 128}, num_warps=8, num_stages=2),
    ],
    key=["D", "K_SIZE"],
)
@triton.jit
def gated_shortconv_bwd_dw_splits_kernel(
    X_ptr, dConv_ptr, dW_part_ptr,
    B, S, D,
    stride_xb, stride_xs, stride_xd,
    stride_dcb, stride_dcs, stride_dcd,
    stride_pb, stride_ps, stride_pd, stride_pk,
    SPLIT_S: tl.constexpr,
    K_SIZE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Split-S paralel tiled dW indirgemesi (sıfır atomic_add, sıfır-kopya strided x!)."""
    pid_b = tl.program_id(0)
    pid_sp = tl.program_id(1)
    pid_d = tl.program_id(2)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    base_x = pid_b * stride_xb
    base_dc = pid_b * stride_dcb
    s0 = pid_sp * SPLIT_S
    s1 = tl.minimum(S, s0 + SPLIT_S)
    out_base = pid_b * stride_pb + pid_sp * stride_ps

    for j in tl.static_range(K_SIZE):
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for t0 in range(s0, s1, BLOCK_S):
            t_idx = t0 + tl.arange(0, BLOCK_S)
            t_mask = (t_idx < s1) & (t_idx >= j)
            m2d = t_mask[:, None] & d_mask[None, :]
            safe_t = tl.where(t_mask, t_idx - j, 0)
            x_tile = tl.load(
                X_ptr + base_x + safe_t[:, None] * stride_xs + offs_d[None, :] * stride_xd,
                mask=m2d, other=0.0,
            ).to(tl.float32)
            dc_tile = tl.load(
                dConv_ptr + base_dc + t_idx[:, None] * stride_dcs + offs_d[None, :] * stride_dcd,
                mask=m2d, other=0.0,
            ).to(tl.float32)
            acc += tl.sum(x_tile * dc_tile, axis=0)
        tl.store(
            dW_part_ptr + out_base + offs_d * stride_pd + j * stride_pk,
            acc, mask=d_mask,
        )


class TritonGatedShortConvFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, w):
        # .chunk(2) gibi son ekseni bitişik view'larda .contiguous() kopyası ATLANIR (-60 MB & sıfır DtoD!)
        if x.stride(-1) != 1:
            x = x.contiguous()
        if gate.stride(-1) != 1:
            gate = gate.contiguous()
        if w.stride(-1) != 1 or not w.is_contiguous():
            w = w.contiguous()
        B, S, D = x.shape
        K = w.shape[1]

        y = torch.empty((B, S, D), device=x.device, dtype=x.dtype)
        grid = lambda meta: (B, triton.cdiv(S, meta["BLOCK_S"]), triton.cdiv(D, meta["BLOCK_D"]))
        gated_shortconv_fwd_kernel[grid](
            x, gate, w, y,
            B, S, D,
            x.stride(0), x.stride(1), x.stride(2),
            gate.stride(0), gate.stride(1), gate.stride(2),
            y.stride(0), y.stride(1), y.stride(2),
            w.stride(0), w.stride(1),
            K_SIZE=K,
        )
        ctx.save_for_backward(x, gate, w)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, gate, w = ctx.saved_tensors
        if dy.stride(-1) != 1:
            dy = dy.contiguous()
        B, S, D = x.shape
        K = w.shape[1]

        dconv = torch.empty((B, S, D), device=x.device, dtype=x.dtype)
        dgate = torch.empty((B, S, D), device=x.device, dtype=x.dtype)
        grid_dg = lambda meta: (B, triton.cdiv(S, meta["BLOCK_S"]), triton.cdiv(D, meta["BLOCK_D"]))
        gated_shortconv_bwd_dconv_dgate_recomp_kernel[grid_dg](
            x, gate, w, dy, dconv, dgate,
            B, S, D,
            x.stride(0), x.stride(1), x.stride(2),
            gate.stride(0), gate.stride(1), gate.stride(2),
            dy.stride(0), dy.stride(1), dy.stride(2),
            dconv.stride(0), dconv.stride(1), dconv.stride(2),
            w.stride(0), w.stride(1),
            K_SIZE=K,
        )

        dx = torch.empty((B, S, D), device=x.device, dtype=x.dtype)
        grid_dx = lambda meta: (B, triton.cdiv(S, meta["BLOCK_S"]), triton.cdiv(D, meta["BLOCK_D"]))
        gated_shortconv_bwd_dx_kernel[grid_dx](
            dconv, w, dx,
            B, S, D,
            dconv.stride(0), dconv.stride(1), dconv.stride(2),
            w.stride(0), w.stride(1),
            K_SIZE=K,
        )

        split_s = 256
        num_splits = triton.cdiv(S, split_s)
        dw_part = torch.empty((B, num_splits, D, K), device=x.device, dtype=torch.float32)
        grid_dw = lambda meta: (B, num_splits, triton.cdiv(D, meta["BLOCK_D"]))
        gated_shortconv_bwd_dw_splits_kernel[grid_dw](
            x, dconv, dw_part,
            B, S, D,
            x.stride(0), x.stride(1), x.stride(2),
            dconv.stride(0), dconv.stride(1), dconv.stride(2),
            dw_part.stride(0), dw_part.stride(1), dw_part.stride(2), dw_part.stride(3),
            SPLIT_S=split_s, K_SIZE=K,
        )
        dw = dw_part.sum(dim=(0, 1)).to(w.dtype)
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
# 3b. TRITON KERNEL: Plain 2L-FFN (SiLU Backward Recompute -> -72 MB VRAM!)
# =========================================================
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 512}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=8),
    ],
    key=["n_elements"],
    restore_value=["dH_ptr"],
)
@triton.jit
def silu_recomp_bwd_kernel(
    Z_ptr, dH_ptr, H_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Tek geçişte h=silu(z) üretir ve dH'yi yerinde dz = dH * silu'(z) üzerine yazar."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    z = tl.load(Z_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dh = tl.load(dH_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(z)
    h = z * sig
    dz = dh * (sig * (1.0 + z * (1.0 - sig)))

    tl.store(H_ptr + offs, h.to(H_ptr.dtype.element_ty), mask=mask)
    tl.store(dH_ptr + offs, dz.to(dH_ptr.dtype.element_ty), mask=mask)


class Plain2LFFNFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w1: torch.Tensor, w_down: torch.Tensor):
        z1 = torch.nn.functional.linear(x, w1)
        h1 = torch.nn.functional.silu(z1)
        out = torch.nn.functional.linear(h1, w_down)
        del h1
        ctx.save_for_backward(x, z1, w1, w_down)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, z1, w1, w_down = ctx.saved_tensors
        orig_shape = x.shape
        d_in = w1.size(1)
        h_dim = w1.size(0)
        d_out = w_down.size(0)
        n_rows = x.numel() // d_in

        dout_2d = grad_out.reshape(n_rows, d_out).contiguous()
        dh1 = torch.nn.functional.linear(dout_2d, w_down.t()).contiguous()
        z1_c = z1.reshape(n_rows, h_dim).contiguous()
        h1_buf = torch.empty((n_rows, h_dim), device=x.device, dtype=x.dtype)

        n_el = n_rows * h_dim
        grid = lambda meta: (triton.cdiv(n_el, meta["BLOCK_SIZE"]),)
        silu_recomp_bwd_kernel[grid](z1_c, dh1, h1_buf, n_el)
        dz1 = dh1  # Yerinde dz1 olarak güncellendi!

        dw_down = dout_2d.t() @ h1_buf if ctx.needs_input_grad[2] else None
        del h1_buf

        dx = torch.nn.functional.linear(dz1, w1.t()).view(*orig_shape) if ctx.needs_input_grad[0] else None
        if ctx.needs_input_grad[1]:
            x_2d = x.reshape(n_rows, d_in).contiguous()
            dw1 = dz1.t() @ x_2d
        else:
            dw1 = None
        return dx, dw1, dw_down


def triton_plain_2l_ffn(x: torch.Tensor, w1: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
    """Plain 2L-FFN: ileri geçişte h1=silu(z1) aktivasyonunu VRAM'de tutmaz (-72 MB)."""
    if (not x.is_cuda) or (not torch.is_grad_enabled()) or (not any(t.requires_grad for t in (x, w1, w_down))):
        return torch.nn.functional.linear(
            torch.nn.functional.silu(torch.nn.functional.linear(x, w1)),
            w_down,
        )
    return Plain2LFFNFunction.apply(x, w1, w_down)


# =========================================================
# 3c. TRITON KERNEL: Fused ChunkRouter Cosine Boundary Prob (-42 MB VRAM!)
# =========================================================
@triton.jit
def cosine_boundary_fwd_kernel(
    Q_ptr, K_ptr, P_ptr, InvQn_ptr, InvKn_ptr, Cos_ptr,
    L, D,
    stride_qb, stride_qs, stride_qd,
    stride_kb, stride_ks, stride_kd,
    stride_pb, stride_ps,
    eps,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    t = tl.program_id(1)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D

    q = tl.load(Q_ptr + b * stride_qb + t * stride_qs + offs_d * stride_qd, mask=d_mask, other=0.0).to(tl.float32)
    k = tl.load(K_ptr + b * stride_kb + t * stride_ks + offs_d * stride_kd, mask=d_mask, other=0.0).to(tl.float32)
    inv_qn = 1.0 / tl.maximum(tl.sqrt(tl.sum(q * q, axis=0)), eps)
    inv_kn = 1.0 / tl.maximum(tl.sqrt(tl.sum(k * k, axis=0)), eps)

    p_off = b * stride_pb + t * stride_ps
    tl.store(InvQn_ptr + p_off, inv_qn)
    tl.store(InvKn_ptr + p_off, inv_kn)

    if t == 0:
        tl.store(Cos_ptr + p_off, -1.0)
        tl.store(P_ptr + p_off, 1.0)
    else:
        k_prev = tl.load(K_ptr + b * stride_kb + (t - 1) * stride_ks + offs_d * stride_kd, mask=d_mask, other=0.0).to(tl.float32)
        inv_kp = 1.0 / tl.maximum(tl.sqrt(tl.sum(k_prev * k_prev, axis=0)), eps)
        cos = tl.sum(q * k_prev, axis=0) * inv_qn * inv_kp
        p_raw = 0.5 * (1.0 - cos)
        p_clamped = tl.minimum(tl.maximum(p_raw, 0.0), 1.0)
        tl.store(Cos_ptr + p_off, cos)
        tl.store(P_ptr + p_off, p_clamped)


@triton.jit
def cosine_boundary_bwd_kernel(
    Q_ptr, K_ptr, dP_ptr, InvQn_ptr, InvKn_ptr, Cos_ptr, dQ_ptr, dK_ptr,
    L, D,
    stride_qb, stride_qs, stride_qd,
    stride_kb, stride_ks, stride_kd,
    stride_pb, stride_ps,
    NEED_DQ: tl.constexpr,
    NEED_DK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    t = tl.program_id(1)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D

    if NEED_DQ:
        if t == 0:
            dq = tl.zeros((BLOCK_D,), dtype=tl.float32)
        else:
            p_off = b * stride_pb + t * stride_ps
            dp = tl.load(dP_ptr + p_off).to(tl.float32)
            cos = tl.load(Cos_ptr + p_off)
            p_raw = 0.5 * (1.0 - cos)
            dcos = tl.where((p_raw > 0.0) & (p_raw < 1.0), -0.5 * dp, 0.0)
            inv_qn = tl.load(InvQn_ptr + p_off)
            inv_kp = tl.load(InvKn_ptr + b * stride_pb + (t - 1) * stride_ps)
            q = tl.load(Q_ptr + b * stride_qb + t * stride_qs + offs_d * stride_qd, mask=d_mask, other=0.0).to(tl.float32)
            k_prev = tl.load(K_ptr + b * stride_kb + (t - 1) * stride_ks + offs_d * stride_kd, mask=d_mask, other=0.0).to(tl.float32)
            q_hat = q * inv_qn
            k_hat = k_prev * inv_kp
            dq = dcos * inv_qn * (k_hat - cos * q_hat)
        tl.store(dQ_ptr + b * stride_qb + t * stride_qs + offs_d * stride_qd, dq.to(dQ_ptr.dtype.element_ty), mask=d_mask)

    if NEED_DK:
        if t >= L - 1:
            dk = tl.zeros((BLOCK_D,), dtype=tl.float32)
        else:
            p_next_off = b * stride_pb + (t + 1) * stride_ps
            dp_n = tl.load(dP_ptr + p_next_off).to(tl.float32)
            cos_n = tl.load(Cos_ptr + p_next_off)
            p_raw_n = 0.5 * (1.0 - cos_n)
            dcos_n = tl.where((p_raw_n > 0.0) & (p_raw_n < 1.0), -0.5 * dp_n, 0.0)
            inv_qn_n = tl.load(InvQn_ptr + p_next_off)
            inv_kn = tl.load(InvKn_ptr + b * stride_pb + t * stride_ps)
            q_next = tl.load(Q_ptr + b * stride_qb + (t + 1) * stride_qs + offs_d * stride_qd, mask=d_mask, other=0.0).to(tl.float32)
            k_cur = tl.load(K_ptr + b * stride_kb + t * stride_ks + offs_d * stride_kd, mask=d_mask, other=0.0).to(tl.float32)
            q_hat_n = q_next * inv_qn_n
            k_hat = k_cur * inv_kn
            dk = dcos_n * inv_kn * (q_hat_n - cos_n * k_hat)
        tl.store(dK_ptr + b * stride_kb + t * stride_ks + offs_d * stride_kd, dk.to(dK_ptr.dtype.element_ty), mask=d_mask)


class TritonCosineBoundaryFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q_raw: torch.Tensor, k_raw: torch.Tensor, eps: float):
        q_c = q_raw.contiguous()
        k_c = k_raw.contiguous()
        B, L, D = q_c.shape
        p = torch.empty((B, L), device=q_c.device, dtype=torch.float32)
        inv_qn = torch.empty((B, L), device=q_c.device, dtype=torch.float32)
        inv_kn = torch.empty((B, L), device=q_c.device, dtype=torch.float32)
        cos_raw = torch.empty((B, L), device=q_c.device, dtype=torch.float32)

        block_d = triton.next_power_of_2(D)
        warps = 2 if block_d <= 128 else (4 if block_d <= 512 else 8)
        cosine_boundary_fwd_kernel[(B, L)](
            q_c, k_c, p, inv_qn, inv_kn, cos_raw,
            L, D,
            q_c.stride(0), q_c.stride(1), q_c.stride(2),
            k_c.stride(0), k_c.stride(1), k_c.stride(2),
            p.stride(0), p.stride(1),
            float(eps),
            BLOCK_D=block_d,
            num_warps=warps,
        )
        ctx.save_for_backward(q_c, k_c, inv_qn, inv_kn, cos_raw)
        ctx.meta = (L, D, block_d, warps)
        return p

    @staticmethod
    def backward(ctx, dP: torch.Tensor):
        q_c, k_c, inv_qn, inv_kn, cos_raw = ctx.saved_tensors
        L, D, block_d, warps = ctx.meta
        B = q_c.size(0)
        dP_c = dP.contiguous()
        need_dq = ctx.needs_input_grad[0]
        need_dk = ctx.needs_input_grad[1]

        dq = torch.empty_like(q_c) if need_dq else q_c
        dk = torch.empty_like(k_c) if need_dk else k_c
        cosine_boundary_bwd_kernel[(B, L)](
            q_c, k_c, dP_c, inv_qn, inv_kn, cos_raw, dq, dk,
            L, D,
            q_c.stride(0), q_c.stride(1), q_c.stride(2),
            k_c.stride(0), k_c.stride(1), k_c.stride(2),
            dP_c.stride(0), dP_c.stride(1),
            NEED_DQ=need_dq, NEED_DK=need_dk,
            BLOCK_D=block_d,
            num_warps=warps,
        )
        return (dq if need_dq else None), (dk if need_dk else None), None


def triton_cosine_boundary_prob(q_raw: torch.Tensor, k_raw: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """ChunkRouter için sıfır ara FP32 q/k normalizasyonlu Triton kosinüs sınır olasılığı."""
    B, L, D = q_raw.shape
    if (not q_raw.is_cuda) or L <= 1 or D > 1024:
        q = torch.nn.functional.normalize(q_raw.float(), dim=-1, eps=eps)
        k = torch.nn.functional.normalize(k_raw.float(), dim=-1, eps=eps)
        p0 = torch.ones((B, 1), device=q_raw.device, dtype=torch.float32)
        if L > 1:
            cos_sim = (q[:, 1:, :] * k[:, :-1, :]).sum(dim=-1)
            return torch.cat([p0, 0.5 * (1.0 - cos_sim)], dim=1).clamp(0.0, 1.0)
        return p0
    return TritonCosineBoundaryFunction.apply(q_raw, k_raw, eps)


# =========================================================
# 3d. BELLEK OPTİMİZASYONU: Chunked Linear + Cross-Entropy (-125 MB VRAM!)
# =========================================================
class ChunkedLinearCEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, chunk_size: int, k_per_row: int, ignore_index: int):
        N, D = x.shape
        V = weight.size(0) // k_per_row
        loss_sum = torch.zeros((), device=x.device, dtype=torch.float32)
        valid_sum = torch.zeros((), device=x.device, dtype=torch.float32)

        with torch.no_grad():
            for i in range(0, N, chunk_size):
                j = min(N, i + chunk_size)
                logits_c = torch.nn.functional.linear(x[i:j], weight).reshape(-1, V)
                tgt_c = targets[i:j].reshape(-1)
                if ignore_index is not None:
                    valid_c = tgt_c != ignore_index
                    safe_tgt = torch.where(valid_c, tgt_c, torch.zeros_like(tgt_c))
                    nll = torch.nn.functional.cross_entropy(logits_c, safe_tgt, reduction="none")
                    vm = valid_c.float()
                    loss_sum.add_((nll * vm).sum())
                    valid_sum.add_(vm.sum())
                else:
                    nll = torch.nn.functional.cross_entropy(logits_c, tgt_c, reduction="sum")
                    loss_sum.add_(nll.float())
                    valid_sum.add_(float(tgt_c.numel()))

        ctx.save_for_backward(x, weight, targets, valid_sum)
        ctx.meta = (chunk_size, k_per_row, ignore_index, V)
        return loss_sum / valid_sum.clamp(min=1.0)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, targets, valid_sum = ctx.saved_tensors
        chunk_size, k_per_row, ignore_index, V = ctx.meta
        N, D = x.shape
        scale = grad_out.float() / valid_sum.clamp(min=1.0)

        need_x = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        dx = torch.empty_like(x) if need_x else None
        dw_f32 = torch.zeros_like(weight, dtype=torch.float32) if need_w else None

        with torch.no_grad():
            neg_one = torch.full((chunk_size * k_per_row, 1), -1.0, device=x.device, dtype=torch.float32)
            for i in range(0, N, chunk_size):
                j = min(N, i + chunk_size)
                x_c = x[i:j]
                logits_c = torch.nn.functional.linear(x_c, weight).reshape(-1, V)
                probs = torch.softmax(logits_c.float(), dim=-1)
                tgt_c = targets[i:j].reshape(-1)
                n_sub = probs.size(0)
                if ignore_index is not None:
                    valid_c = tgt_c != ignore_index
                    safe_tgt = torch.where(valid_c, tgt_c, torch.zeros_like(tgt_c))
                    probs.scatter_add_(1, safe_tgt.unsqueeze(1), neg_one[:n_sub])
                    row_scale = (valid_c.float() * scale).unsqueeze(1)
                else:
                    probs.scatter_add_(1, tgt_c.unsqueeze(1), neg_one[:n_sub])
                    row_scale = scale

                dlogits = (probs * row_scale).to(x.dtype).reshape(j - i, k_per_row * V)
                if need_x:
                    dx[i:j] = torch.nn.functional.linear(dlogits, weight.t())
                if need_w:
                    dw_f32.add_((dlogits.t() @ x_c).float())

        dw = dw_f32.to(weight.dtype) if need_w else None
        return dx, dw, None, None, None, None


def chunked_linear_cross_entropy(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 2048,
    k_per_row: int = 1,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Dev logit tensörlerini bellekte açmadan parçalı (chunked) Linear + CrossEntropy hesaplar."""
    return ChunkedLinearCEFunction.apply(x, weight, targets, chunk_size, k_per_row, ignore_index)


# =========================================================
# 4. TRITON KERNEL: BF16 Master Weight + Stochastic Rounding AdamW (Gruplu & Tekil)
#    - Autotuned BLOCK_SIZE / num_warps + Multi-tensor pointer-array gruplu kernel
#    - Streaming eviction_policy="evict_first" (L2 cache kirletmez!)
#    - Opsiyonel BF16-SR momentum (m): Optimizer VRAM & DRAM trafiği %25 azalır!
# =========================================================
@triton.jit
def _fp32_to_bf16_sr(x_f32, seed, offs):
    bits = x_f32.to(tl.uint32, bitcast=True)
    is_fin = (bits & 0x7F800000) != 0x7F800000
    rand16 = tl.randint(seed, offs).to(tl.uint32) & 0x0000FFFF
    return tl.where(is_fin, (bits + rand16) & 0xFFFF0000, bits).to(tl.float32, bitcast=True).to(tl.bfloat16)


@triton.jit
def bf16_sr_adamw_grouped_kernel(
    p_ptrs_ptr, g_ptrs_ptr, m_ptrs_ptr, v_ptrs_ptr,
    n_elems_ptr, block_tid_ptr, block_off_ptr,
    lr_ptr, bc1_ptr, bc2_ptr, step_ptr,
    beta1, beta2, eps, wd,
    USE_SR: tl.constexpr,
    M_IS_BF16: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Tek kernel fırlatmasında tüm BF16 AdamW tensörlerini günceller (CUDA Graph uyumlu)."""
    pid = tl.program_id(0)
    tid = tl.load(block_tid_ptr + pid)
    off0 = tl.load(block_off_ptr + pid)
    n_el = tl.load(n_elems_ptr + tid)

    p_ptr = tl.load(p_ptrs_ptr + tid).to(tl.pointer_type(tl.bfloat16))
    g_ptr = tl.load(g_ptrs_ptr + tid).to(tl.pointer_type(tl.bfloat16))
    v_ptr = tl.load(v_ptrs_ptr + tid).to(tl.pointer_type(tl.float32))
    if M_IS_BF16:
        m_ptr = tl.load(m_ptrs_ptr + tid).to(tl.pointer_type(tl.bfloat16))
    else:
        m_ptr = tl.load(m_ptrs_ptr + tid).to(tl.pointer_type(tl.float32))

    offs = off0 + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_el

    lr = tl.load(lr_ptr)
    bc1 = tl.load(bc1_ptr)
    bc2 = tl.load(bc2_ptr)
    step_val = tl.load(step_ptr)
    seed = (step_val * 1000003 + tid * 9176) & 0x7FFFFFFF

    p = tl.load(p_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    v = tl.load(v_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * g * g
    m_hat = m / bc1
    v_hat = v / bc2
    p_new = p * (1.0 - lr * wd) - lr * m_hat / (tl.sqrt(v_hat) + eps)

    if M_IS_BF16:
        m_bf16 = _fp32_to_bf16_sr(m, seed ^ 0x5A5A5A5A, offs) if USE_SR else m.to(tl.bfloat16)
        tl.store(m_ptr + offs, m_bf16, mask=mask, eviction_policy="evict_first")
    else:
        tl.store(m_ptr + offs, m, mask=mask, eviction_policy="evict_first")

    tl.store(v_ptr + offs, v, mask=mask, eviction_policy="evict_first")
    p_bf16 = _fp32_to_bf16_sr(p_new, seed, offs) if USE_SR else p_new.to(tl.bfloat16)
    tl.store(p_ptr + offs, p_bf16, mask=mask, eviction_policy="evict_first")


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
        m_bf16 = _fp32_to_bf16_sr(m, seed ^ 0x5A5A5A5A, offs) if USE_SR else m.to(tl.bfloat16)
        tl.store(M_ptr + offs, m_bf16, mask=mask, eviction_policy="evict_first")
    else:
        tl.store(M_ptr + offs, m, mask=mask, eviction_policy="evict_first")

    tl.store(V_ptr + offs, v, mask=mask, eviction_policy="evict_first")
    p_bf16 = _fp32_to_bf16_sr(p_new, seed, offs) if USE_SR else p_new.to(tl.bfloat16)
    tl.store(P_ptr + offs, p_bf16, mask=mask, eviction_policy="evict_first")


def _build_multi_tensor_chunks(tensors, block_size: int = 1024):
    tids, offs, n_elems = [], [], []
    for tid, n in enumerate(tensors):
        n_elems.append(n)
        for off in range(0, n, block_size):
            tids.append(tid)
            offs.append(off)
    return n_elems, tids, offs


class BF16SRAdamW(torch.optim.Optimizer):
    """
    Saf BF16 Master Weight AdamW + Triton Bit-Seviyesi Stochastic Rounding (Gruplu & CUDA Graph uyumlu!).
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
        self._resume_step = 0
        self._graph_mode = False
        self._lr_t = None
        self._b1_pow = None
        self._b2_pow = None
        self._bc1_t = None
        self._bc2_t = None
        self._step_t = None
        self._grouped_cache = {}

    def _ensure_gpu_scalars(self, device: torch.device):
        if self._lr_t is None:
            init_lr = float(self.param_groups[0]["lr"])
            b1, b2 = self.param_groups[0].get("betas", (0.9, 0.95))
            sc = int(self._resume_step)
            b1p = float(b1) ** sc if sc > 0 else 1.0
            b2p = float(b2) ** sc if sc > 0 else 1.0
            self._lr_t = torch.tensor(init_lr, dtype=torch.float32, device=device)
            self._b1_pow = torch.tensor(b1p, dtype=torch.float32, device=device)
            self._b2_pow = torch.tensor(b2p, dtype=torch.float32, device=device)
            self._bc1_t = torch.tensor(1.0 - b1p, dtype=torch.float32, device=device)
            self._bc2_t = torch.tensor(1.0 - b2p, dtype=torch.float32, device=device)
            self._step_t = torch.tensor(sc, dtype=torch.int32, device=device)

    def state_dict(self):
        cur_step = int(self._step_t.item()) if self._step_t is not None else int(self._step_count)
        return {"optimizer": super().state_dict(), "step_count": cur_step}

    def load_state_dict(self, state_dict):
        wrapped = isinstance(state_dict, dict) and ("optimizer" in state_dict)
        opt_sd = state_dict["optimizer"] if wrapped else state_dict
        step_count = int(state_dict.get("step_count", 0)) if isinstance(state_dict, dict) else 0

        saved_m_by_gp = {}
        saved_v_by_gp = {}
        raw_state = opt_sd.get("state", {})
        for g_idx, (sg, cg) in enumerate(zip(opt_sd.get("param_groups", []), self.param_groups)):
            for p_idx, sid in enumerate(sg.get("params", [])):
                st = raw_state.get(sid)
                if isinstance(st, dict):
                    if "m" in st and torch.is_tensor(st["m"]):
                        saved_m_by_gp[(g_idx, p_idx)] = st["m"]
                    if "v" in st and torch.is_tensor(st["v"]):
                        saved_v_by_gp[(g_idx, p_idx)] = st["v"]

        super().load_state_dict(opt_sd)

        for g_idx, cg in enumerate(self.param_groups):
            for p_idx, p in enumerate(cg.get("params", [])):
                st = self.state.get(p)
                if not isinstance(st, dict) or not st:
                    continue
                if (g_idx, p_idx) in saved_m_by_gp:
                    st["m"] = saved_m_by_gp[(g_idx, p_idx)].detach().clone().to(device=p.device, dtype=self.m_dtype).contiguous()
                elif "m" in st and torch.is_tensor(st["m"]):
                    st["m"] = st["m"].to(device=p.device, dtype=self.m_dtype).contiguous()
                if (g_idx, p_idx) in saved_v_by_gp:
                    st["v"] = saved_v_by_gp[(g_idx, p_idx)].detach().clone().to(device=p.device, dtype=torch.float32).contiguous()
                elif "v" in st and torch.is_tensor(st["v"]):
                    st["v"] = st["v"].to(device=p.device, dtype=torch.float32).contiguous()

        self._step_count = step_count
        self._resume_step = step_count
        self._lr_t = None
        self._b1_pow = None
        self._b2_pow = None
        self._bc1_t = None
        self._bc2_t = None
        self._step_t = None
        self._grouped_cache.clear()

    def set_lr(self, lr: float):
        for g in self.param_groups:
            g["lr"] = lr
        if self._lr_t is not None:
            self._lr_t.fill_(lr)

    @torch.no_grad()
    def step(self):
        self._step_count += 1
        m_is_bf16 = (self.m_dtype == torch.bfloat16)
        scalars_updated = False
        block_size = 1024

        for g_idx, group in enumerate(self.param_groups):
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]

            batched_items = []
            fallback_items = []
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

                state = self.state[p]
                if "m" not in state:
                    state["m"] = torch.zeros_like(p, dtype=self.m_dtype)
                    state["v"] = torch.zeros_like(p, dtype=torch.float32)
                g_t = p.grad
                if p.is_cuda and p.is_contiguous() and g_t.is_contiguous() and state["m"].is_contiguous() and state["v"].is_contiguous():
                    batched_items.append((p, g_t, state["m"], state["v"]))
                else:
                    fallback_items.append((p_idx, p, g_t.contiguous(), state["m"], state["v"]))

            if batched_items:
                dev = batched_items[0][0].device
                sig = tuple((p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr(), p.numel()) for p, g, m, v in batched_items)
                cached = self._grouped_cache.get(g_idx)
                if cached is None or cached["sig"] != sig:
                    p_ptrs = torch.tensor([x[0].data_ptr() for x in batched_items], device=dev, dtype=torch.int64)
                    g_ptrs = torch.tensor([x[1].data_ptr() for x in batched_items], device=dev, dtype=torch.int64)
                    m_ptrs = torch.tensor([x[2].data_ptr() for x in batched_items], device=dev, dtype=torch.int64)
                    v_ptrs = torch.tensor([x[3].data_ptr() for x in batched_items], device=dev, dtype=torch.int64)
                    n_list, tids, offs = _build_multi_tensor_chunks([x[4] for x in sig], block_size=block_size)
                    cached = {
                        "sig": sig,
                        "p_ptrs": p_ptrs,
                        "g_ptrs": g_ptrs,
                        "m_ptrs": m_ptrs,
                        "v_ptrs": v_ptrs,
                        "n_elems": torch.tensor(n_list, device=dev, dtype=torch.int32),
                        "block_tids": torch.tensor(tids, device=dev, dtype=torch.int32),
                        "block_offs": torch.tensor(offs, device=dev, dtype=torch.int32),
                        "num_blocks": len(tids),
                    }
                    self._grouped_cache[g_idx] = cached

                bf16_sr_adamw_grouped_kernel[(cached["num_blocks"],)](
                    cached["p_ptrs"], cached["g_ptrs"], cached["m_ptrs"], cached["v_ptrs"],
                    cached["n_elems"], cached["block_tids"], cached["block_offs"],
                    self._lr_t, self._bc1_t, self._bc2_t, self._step_t,
                    beta1, beta2, eps, wd,
                    USE_SR=self.use_sr,
                    M_IS_BF16=m_is_bf16,
                    BLOCK_SIZE=block_size,
                    num_warps=4,
                )

            for p_idx, p, g, m, v in fallback_items:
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
#    - Şekil-gruplu batched BF16 Newton-Schulz + tekil pointer-array Triton SR!
#    - Toplam bellek (Muon param): 2 B (BF16 weight) + 2 B (BF16-SR buf) = 4 B/param!
#    - Embedding / LM Head / Router / Norm / 1D için: BF16SRAdamW!
# =========================================================
@triton.jit
def bf16_sr_muon_momentum_grouped_kernel(
    g_ptrs_ptr, buf_ptrs_ptr, nest_ptrs_ptr,
    n_elems_ptr, block_tid_ptr, block_off_ptr,
    step_ptr, beta,
    USE_SR: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Tek kernel fırlatmasında tüm Muon momentum buffer'larını (BF16-SR) ve Nesterov girdisini üretir."""
    pid = tl.program_id(0)
    tid = tl.load(block_tid_ptr + pid)
    off0 = tl.load(block_off_ptr + pid)
    n_el = tl.load(n_elems_ptr + tid)

    g_ptr = tl.load(g_ptrs_ptr + tid).to(tl.pointer_type(tl.bfloat16))
    buf_ptr = tl.load(buf_ptrs_ptr + tid).to(tl.pointer_type(tl.bfloat16))
    nest_ptr = tl.load(nest_ptrs_ptr + tid).to(tl.pointer_type(tl.bfloat16))

    offs = off0 + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_el
    step_val = tl.load(step_ptr)
    seed = (step_val * 1000003 + tid * 9176 + 313) & 0x7FFFFFFF

    g = tl.load(g_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    b = tl.load(buf_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    b_new = beta * b + g
    b_bf16 = _fp32_to_bf16_sr(b_new, seed, offs) if USE_SR else b_new.to(tl.bfloat16)
    tl.store(buf_ptr + offs, b_bf16, mask=mask, eviction_policy="evict_first")

    g_nest = g + beta * b_new
    tl.store(nest_ptr + offs, g_nest.to(tl.bfloat16), mask=mask, eviction_policy="evict_first")


@triton.jit
def bf16_sr_muon_apply_grouped_kernel(
    p_ptrs_ptr, u_ptrs_ptr, rms_scales_ptr,
    n_elems_ptr, block_tid_ptr, block_off_ptr,
    lr_ptr, step_ptr, wd,
    USE_SR: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Tek kernel fırlatmasında tüm Muon parametrelerine BF16-SR güncellemeyi uygular."""
    pid = tl.program_id(0)
    tid = tl.load(block_tid_ptr + pid)
    off0 = tl.load(block_off_ptr + pid)
    n_el = tl.load(n_elems_ptr + tid)
    rms_scale = tl.load(rms_scales_ptr + tid)

    p_ptr = tl.load(p_ptrs_ptr + tid).to(tl.pointer_type(tl.bfloat16))
    u_ptr = tl.load(u_ptrs_ptr + tid).to(tl.pointer_type(tl.bfloat16))

    offs = off0 + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_el
    lr = tl.load(lr_ptr)
    step_val = tl.load(step_ptr)
    decay_factor = 1.0 - lr * wd
    lr_scaled = lr * rms_scale
    seed = (step_val * 1000003 + tid * 9176 + 777) & 0x7FFFFFFF

    p = tl.load(p_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    u = tl.load(u_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    p_new = p * decay_factor - lr_scaled * u

    p_bf16 = _fp32_to_bf16_sr(p_new, seed, offs) if USE_SR else p_new.to(tl.bfloat16)
    tl.store(p_ptr + offs, p_bf16, mask=mask, eviction_policy="evict_first")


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

    p_bf16 = _fp32_to_bf16_sr(p_new, seed, offs) if USE_SR else p_new.to(tl.bfloat16)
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
    Varsayılan Hibrit Optimizer (Şekil-Gruplu Batched NS + CUDA Graph uyumlu!):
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
        self._resume_step = 0
        self._base_muon_lr = lr
        self._base_adam_lr = adam_lr
        self._graph_mode = False
        self._muon_lr_t = None
        self._step_t = None
        self._batched_cache = {}
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay)
        super().__init__(self.muon_params, defaults)

    def _ensure_gpu_scalars(self, device: torch.device):
        if self._muon_lr_t is None:
            init_lr = float(self.param_groups[0]["lr"])
            self._muon_lr_t = torch.tensor(init_lr, dtype=torch.float32, device=device)
            self._step_t = torch.tensor(int(self._resume_step), dtype=torch.int32, device=device)

    def state_dict(self):
        cur_step = int(self._step_t.item()) if self._step_t is not None else int(self._step_count)
        return {
            "muon": super().state_dict(),
            "adam": self.adam_opt.state_dict(),
            "step_count": cur_step,
        }

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict["muon"])
        for p, st in self.state.items():
            if isinstance(st, dict) and "buf" in st and torch.is_tensor(st["buf"]):
                st["buf"] = st["buf"].to(device=p.device, dtype=p.dtype).contiguous()
        self.adam_opt.load_state_dict(state_dict["adam"])
        sc = int(state_dict.get("step_count", 0))
        self._step_count = sc
        self._resume_step = sc
        self._muon_lr_t = None
        self._step_t = None
        self._batched_cache.clear()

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
        self._batched_cache.clear()
        self.adam_opt._grouped_cache.clear()

    @torch.no_grad()
    def step(self):
        self._step_count += 1
        self.adam_opt.step()

        scalars_updated = False
        block_size = 1024

        for g_idx, group in enumerate(self.param_groups):
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]

            batched_items = []
            fallback_items = []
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

                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(p, dtype=torch.bfloat16)
                buf = state["buf"]
                g = p.grad
                if p.is_cuda and p.is_contiguous() and g.is_contiguous() and buf.is_contiguous():
                    batched_items.append((p, g, buf))
                else:
                    fallback_items.append((p_idx, p, g.contiguous(), buf))

            if batched_items:
                dev = batched_items[0][0].device
                sig = tuple((p.data_ptr(), g.data_ptr(), buf.data_ptr(), p.shape) for p, g, buf in batched_items)
                cached = self._batched_cache.get(g_idx)
                if cached is None or cached["sig"] != sig:
                    # Parametreleri tam (rows, cols) şekline göre grupla ki work_buf içinde bitişik dursunlar
                    shape_groups = {}
                    for orig_i, (p, g, buf) in enumerate(batched_items):
                        sh = (p.shape[-2], p.shape[-1])
                        shape_groups.setdefault(sh, []).append((orig_i, p, g, buf))

                    ordered = []
                    group_spans = []
                    total_elems = 0
                    for (r, c), items in shape_groups.items():
                        elem_start = total_elems
                        n_slices_g = 0
                        for _, p, g, buf in items:
                            n = p.numel()
                            ordered.append((p, g, buf, n, 0.2 * math.sqrt(max(r, c))))
                            total_elems += n
                            n_slices_g += n // (r * c)
                        group_spans.append((elem_start, total_elems, n_slices_g, r, c))

                    work_buf = torch.empty((total_elems,), device=dev, dtype=torch.bfloat16)
                    nest_views = []
                    off_e = 0
                    for p, g, buf, n, _ in ordered:
                        nest_views.append(work_buf[off_e : off_e + n])
                        off_e += n

                    n_list, tids, offs = _build_multi_tensor_chunks([x[3] for x in ordered], block_size=block_size)
                    cached = {
                        "sig": sig,
                        "work_buf": work_buf,
                        "group_spans": group_spans,
                        "p_ptrs": torch.tensor([x[0].data_ptr() for x in ordered], device=dev, dtype=torch.int64),
                        "g_ptrs": torch.tensor([x[1].data_ptr() for x in ordered], device=dev, dtype=torch.int64),
                        "buf_ptrs": torch.tensor([x[2].data_ptr() for x in ordered], device=dev, dtype=torch.int64),
                        "u_ptrs": torch.tensor([v.data_ptr() for v in nest_views], device=dev, dtype=torch.int64),
                        "rms_scales": torch.tensor([x[4] for x in ordered], device=dev, dtype=torch.float32),
                        "n_elems": torch.tensor(n_list, device=dev, dtype=torch.int32),
                        "block_tids": torch.tensor(tids, device=dev, dtype=torch.int32),
                        "block_offs": torch.tensor(offs, device=dev, dtype=torch.int32),
                        "num_blocks": len(tids),
                    }
                    self._batched_cache[g_idx] = cached

                # 1) Tüm Muon parametrelerinde tek kernel'da BF16-SR momentum + Nesterov
                bf16_sr_muon_momentum_grouped_kernel[(cached["num_blocks"],)](
                    cached["g_ptrs"], cached["buf_ptrs"], cached["u_ptrs"],
                    cached["n_elems"], cached["block_tids"], cached["block_offs"],
                    self._step_t, beta,
                    USE_SR=self.use_sr,
                    BLOCK_SIZE=block_size,
                    num_warps=4,
                )

                # 2) Şekil grubu başına TEK batched Newton-Schulz (39 yerine ~9 çağrı)
                wb = cached["work_buf"]
                for s0, s1, n_sl, r, c in cached["group_spans"]:
                    blk = wb[s0:s1].view(n_sl, r, c)
                    blk.copy_(zeropower_via_newtonschulz5(blk, steps=self.ns_steps))

                # 3) Tüm Muon parametrelerine tek kernel'da BF16-SR güncelleme
                bf16_sr_muon_apply_grouped_kernel[(cached["num_blocks"],)](
                    cached["p_ptrs"], cached["u_ptrs"], cached["rms_scales"],
                    cached["n_elems"], cached["block_tids"], cached["block_offs"],
                    self._muon_lr_t, self._step_t, wd,
                    USE_SR=self.use_sr,
                    BLOCK_SIZE=block_size,
                    num_warps=4,
                )

            for p_idx, p, g, buf in fallback_items:
                buf_f32 = buf.float().mul_(beta).add_(g.float())
                buf.copy_(buf_f32.to(torch.bfloat16))
                g_nest = g.float() + beta * buf_f32
                update = zeropower_via_newtonschulz5(g_nest, steps=self.ns_steps).contiguous()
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


# =========================================================
# 10. TRITON KERNELS: Fused QKV->QK-RMSNorm->RoPE, HeadGate->Transpose, ShortConv Step, MoE Single Step
# =========================================================
@triton.jit
def _qkv_norm_rope_fwd_kernel(
    QKV_ptr, QW_ptr, KW_ptr, COS_ptr, SIN_ptr, POS_ptr,
    Q_ptr, K_ptr, V_ptr, RSTD_ptr,
    B, S, MAX_SEQ,
    stride_qkv_b, stride_qkv_s,
    stride_qb, stride_qh, stride_qs, stride_qd,
    stride_kb, stride_kh, stride_ks, stride_kd,
    stride_vb, stride_vh, stride_vs, stride_vd,
    stride_cos_s, stride_rb, stride_rs, stride_rh,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROT_HALF: tl.constexpr,
    PASS_DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_PASS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_NORM: tl.constexpr,
    HAS_POS_OFFSET: tl.constexpr,
    SAVE_RSTD: tl.constexpr,
    EPS: tl.constexpr,
):
    pid_bs = tl.program_id(0)
    h_idx = tl.program_id(1)
    n_s_blocks = tl.cdiv(S, BLOCK_S)
    b = pid_bs // n_s_blocks
    s_start = (pid_bs % n_s_blocks) * BLOCK_S
    offs_s = s_start + tl.arange(0, BLOCK_S)
    s_mask = offs_s < S

    if h_idx >= H_Q + H_KV:
        v_h = h_idx - H_Q - H_KV
        src_col_off = (H_Q + H_KV + v_h) * HEAD_DIM
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < HEAD_DIM
        m = s_mask[:, None] & d_mask[None, :]
        src = tl.load(
            QKV_ptr + b * stride_qkv_b + offs_s[:, None] * stride_qkv_s + src_col_off + offs_d[None, :],
            mask=m, other=0.0,
        )
        tl.store(
            V_ptr + b * stride_vb + v_h * stride_vh + offs_s[:, None] * stride_vs + offs_d[None, :],
            src, mask=m,
        )
        return

    is_q = h_idx < H_Q
    local_h = h_idx if is_q else (h_idx - H_Q)
    src_col_off = h_idx * HEAD_DIM

    offs_r = tl.arange(0, BLOCK_HALF)
    r_mask = offs_r < ROT_HALF
    m_r = s_mask[:, None] & r_mask[None, :]

    if ROT_HALF > 0:
        x1 = tl.load(
            QKV_ptr + b * stride_qkv_b + offs_s[:, None] * stride_qkv_s + src_col_off + offs_r[None, :],
            mask=m_r, other=0.0,
        ).to(tl.float32)
        x2 = tl.load(
            QKV_ptr + b * stride_qkv_b + offs_s[:, None] * stride_qkv_s + src_col_off + ROT_HALF + offs_r[None, :],
            mask=m_r, other=0.0,
        ).to(tl.float32)
    else:
        x1 = tl.zeros((BLOCK_S, BLOCK_HALF), dtype=tl.float32)
        x2 = tl.zeros((BLOCK_S, BLOCK_HALF), dtype=tl.float32)

    if PASS_DIM > 0:
        offs_p = tl.arange(0, BLOCK_PASS)
        p_mask = offs_p < PASS_DIM
        m_p = s_mask[:, None] & p_mask[None, :]
        rot_dim: tl.constexpr = 2 * ROT_HALF
        xp = tl.load(
            QKV_ptr + b * stride_qkv_b + offs_s[:, None] * stride_qkv_s + src_col_off + rot_dim + offs_p[None, :],
            mask=m_p, other=0.0,
        ).to(tl.float32)
    else:
        offs_p = tl.arange(0, 1)
        m_p = s_mask[:, None] & False
        xp = tl.zeros((BLOCK_S, 1), dtype=tl.float32)

    if HAS_NORM:
        ss = tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)
        if PASS_DIM > 0:
            ss = ss + tl.sum(xp * xp, axis=1)
        rstd = tl.math.rsqrt(ss / HEAD_DIM + EPS)
        if SAVE_RSTD:
            tl.store(
                RSTD_ptr + b * stride_rb + offs_s * stride_rs + h_idx * stride_rh,
                rstd, mask=s_mask,
            )
        w_ptr = QW_ptr if is_q else KW_ptr
        if ROT_HALF > 0:
            w1 = tl.load(w_ptr + offs_r, mask=r_mask, other=0.0).to(tl.float32)
            w2 = tl.load(w_ptr + ROT_HALF + offs_r, mask=r_mask, other=0.0).to(tl.float32)
            x1 = (x1 * rstd[:, None]) * w1[None, :]
            x2 = (x2 * rstd[:, None]) * w2[None, :]
        if PASS_DIM > 0:
            rot_dim_c: tl.constexpr = 2 * ROT_HALF
            wp = tl.load(w_ptr + rot_dim_c + offs_p, mask=offs_p < PASS_DIM, other=0.0).to(tl.float32)
            xp = (xp * rstd[:, None]) * wp[None, :]

    if ROT_HALF > 0:
        if HAS_POS_OFFSET:
            pos_off = tl.load(POS_ptr).to(tl.int32)
            pos = tl.minimum(pos_off + offs_s, MAX_SEQ - 1)
        else:
            pos = tl.minimum(offs_s, MAX_SEQ - 1)
        c = tl.load(COS_ptr + pos[:, None] * stride_cos_s + offs_r[None, :], mask=m_r, other=1.0).to(tl.float32)
        sn = tl.load(SIN_ptr + pos[:, None] * stride_cos_s + offs_r[None, :], mask=m_r, other=0.0).to(tl.float32)
        y1 = x1 * c - x2 * sn
        y2 = x1 * sn + x2 * c

    out_dt = QKV_ptr.dtype.element_ty
    if is_q:
        q_base = Q_ptr + b * stride_qb + local_h * stride_qh
        if ROT_HALF > 0:
            tl.store(q_base + offs_s[:, None] * stride_qs + offs_r[None, :] * stride_qd, y1.to(out_dt), mask=m_r)
            tl.store(q_base + offs_s[:, None] * stride_qs + (ROT_HALF + offs_r[None, :]) * stride_qd, y2.to(out_dt), mask=m_r)
        if PASS_DIM > 0:
            rot_dim_p: tl.constexpr = 2 * ROT_HALF
            tl.store(q_base + offs_s[:, None] * stride_qs + (rot_dim_p + offs_p[None, :]) * stride_qd, xp.to(out_dt), mask=m_p)
    else:
        k_base = K_ptr + b * stride_kb + local_h * stride_kh
        if ROT_HALF > 0:
            tl.store(k_base + offs_s[:, None] * stride_ks + offs_r[None, :] * stride_kd, y1.to(out_dt), mask=m_r)
            tl.store(k_base + offs_s[:, None] * stride_ks + (ROT_HALF + offs_r[None, :]) * stride_kd, y2.to(out_dt), mask=m_r)
        if PASS_DIM > 0:
            rot_dim_p2: tl.constexpr = 2 * ROT_HALF
            tl.store(k_base + offs_s[:, None] * stride_ks + (rot_dim_p2 + offs_p[None, :]) * stride_kd, xp.to(out_dt), mask=m_p)


@triton.jit
def _qkv_norm_rope_bwd_kernel(
    DQ_ptr, DK_ptr, DV_ptr, QKV_ptr, QW_ptr, KW_ptr, COS_ptr, SIN_ptr, RSTD_ptr,
    DQKV_ptr, DWQ_ptr, DWK_ptr,
    B, S, MAX_SEQ,
    stride_qkv_b, stride_qkv_s,
    stride_dqb, stride_dqh, stride_dqs, stride_dqd,
    stride_dkb, stride_dkh, stride_dks, stride_dkd,
    stride_dvb, stride_dvh, stride_dvs, stride_dvd,
    stride_cos_s, stride_rb, stride_rs, stride_rh,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROT_HALF: tl.constexpr,
    PASS_DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_PASS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_NORM: tl.constexpr,
    ACCUM_DW: tl.constexpr,
    EPS: tl.constexpr,
):
    pid_bs = tl.program_id(0)
    h_idx = tl.program_id(1)
    n_s_blocks = tl.cdiv(S, BLOCK_S)
    b = pid_bs // n_s_blocks
    s_start = (pid_bs % n_s_blocks) * BLOCK_S
    offs_s = s_start + tl.arange(0, BLOCK_S)
    s_mask = offs_s < S

    if h_idx >= H_Q + H_KV:
        v_h = h_idx - H_Q - H_KV
        col_off = (H_Q + H_KV + v_h) * HEAD_DIM
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < HEAD_DIM
        m = s_mask[:, None] & d_mask[None, :]
        dv = tl.load(
            DV_ptr + b * stride_dvb + v_h * stride_dvh + offs_s[:, None] * stride_dvs + offs_d[None, :],
            mask=m, other=0.0,
        )
        tl.store(
            DQKV_ptr + b * stride_qkv_b + offs_s[:, None] * stride_qkv_s + col_off + offs_d[None, :],
            dv, mask=m,
        )
        return

    is_q = h_idx < H_Q
    local_h = h_idx if is_q else (h_idx - H_Q)
    col_off = h_idx * HEAD_DIM

    offs_r = tl.arange(0, BLOCK_HALF)
    r_mask = offs_r < ROT_HALF
    m_r = s_mask[:, None] & r_mask[None, :]

    if ROT_HALF > 0:
        if is_q:
            dq_base = DQ_ptr + b * stride_dqb + local_h * stride_dqh
            dy1 = tl.load(dq_base + offs_s[:, None] * stride_dqs + offs_r[None, :] * stride_dqd, mask=m_r, other=0.0).to(tl.float32)
            dy2 = tl.load(dq_base + offs_s[:, None] * stride_dqs + (ROT_HALF + offs_r[None, :]) * stride_dqd, mask=m_r, other=0.0).to(tl.float32)
        else:
            dk_base = DK_ptr + b * stride_dkb + local_h * stride_dkh
            dy1 = tl.load(dk_base + offs_s[:, None] * stride_dks + offs_r[None, :] * stride_dkd, mask=m_r, other=0.0).to(tl.float32)
            dy2 = tl.load(dk_base + offs_s[:, None] * stride_dks + (ROT_HALF + offs_r[None, :]) * stride_dkd, mask=m_r, other=0.0).to(tl.float32)
        pos = tl.minimum(offs_s, MAX_SEQ - 1)
        c = tl.load(COS_ptr + pos[:, None] * stride_cos_s + offs_r[None, :], mask=m_r, other=1.0).to(tl.float32)
        sn = tl.load(SIN_ptr + pos[:, None] * stride_cos_s + offs_r[None, :], mask=m_r, other=0.0).to(tl.float32)
        g1 = dy1 * c + dy2 * sn
        g2 = -dy1 * sn + dy2 * c
    else:
        g1 = tl.zeros((BLOCK_S, BLOCK_HALF), dtype=tl.float32)
        g2 = tl.zeros((BLOCK_S, BLOCK_HALF), dtype=tl.float32)

    if PASS_DIM > 0:
        offs_p = tl.arange(0, BLOCK_PASS)
        p_mask = offs_p < PASS_DIM
        m_p = s_mask[:, None] & p_mask[None, :]
        rot_dim_p: tl.constexpr = 2 * ROT_HALF
        if is_q:
            gp = tl.load(
                DQ_ptr + b * stride_dqb + local_h * stride_dqh + offs_s[:, None] * stride_dqs + (rot_dim_p + offs_p[None, :]) * stride_dqd,
                mask=m_p, other=0.0,
            ).to(tl.float32)
        else:
            gp = tl.load(
                DK_ptr + b * stride_dkb + local_h * stride_dkh + offs_s[:, None] * stride_dks + (rot_dim_p + offs_p[None, :]) * stride_dkd,
                mask=m_p, other=0.0,
            ).to(tl.float32)
    else:
        offs_p = tl.arange(0, 1)
        p_mask = offs_p < 0
        m_p = s_mask[:, None] & False
        gp = tl.zeros((BLOCK_S, 1), dtype=tl.float32)

    if HAS_NORM:
        rstd = tl.load(RSTD_ptr + b * stride_rb + offs_s * stride_rs + h_idx * stride_rh, mask=s_mask, other=0.0)
        qkv_base = QKV_ptr + b * stride_qkv_b + offs_s[:, None] * stride_qkv_s + col_off
        if ROT_HALF > 0:
            x1 = tl.load(qkv_base + offs_r[None, :], mask=m_r, other=0.0).to(tl.float32)
            x2 = tl.load(qkv_base + ROT_HALF + offs_r[None, :], mask=m_r, other=0.0).to(tl.float32)
            xh1 = x1 * rstd[:, None]
            xh2 = x2 * rstd[:, None]
            if is_q:
                w1 = tl.load(QW_ptr + offs_r, mask=r_mask, other=0.0).to(tl.float32)
                w2 = tl.load(QW_ptr + ROT_HALF + offs_r, mask=r_mask, other=0.0).to(tl.float32)
            else:
                w1 = tl.load(KW_ptr + offs_r, mask=r_mask, other=0.0).to(tl.float32)
                w2 = tl.load(KW_ptr + ROT_HALF + offs_r, mask=r_mask, other=0.0).to(tl.float32)
            dot = tl.sum(g1 * w1[None, :] * xh1, axis=1) + tl.sum(g2 * w2[None, :] * xh2, axis=1)
        else:
            xh1 = tl.zeros((BLOCK_S, BLOCK_HALF), dtype=tl.float32)
            xh2 = tl.zeros((BLOCK_S, BLOCK_HALF), dtype=tl.float32)
            w1 = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
            w2 = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
            dot = tl.zeros((BLOCK_S,), dtype=tl.float32)

        if PASS_DIM > 0:
            rot_dim_x: tl.constexpr = 2 * ROT_HALF
            xp = tl.load(qkv_base + rot_dim_x + offs_p[None, :], mask=m_p, other=0.0).to(tl.float32)
            xhp = xp * rstd[:, None]
            if is_q:
                wp = tl.load(QW_ptr + rot_dim_x + offs_p, mask=p_mask, other=0.0).to(tl.float32)
            else:
                wp = tl.load(KW_ptr + rot_dim_x + offs_p, mask=p_mask, other=0.0).to(tl.float32)
            dot = dot + tl.sum(gp * wp[None, :] * xhp, axis=1)

        inv_d_dot = dot / HEAD_DIM
        if ROT_HALF > 0:
            if ACCUM_DW:
                dw1_tile = tl.sum(tl.where(m_r, g1 * xh1, 0.0), axis=0)
                dw2_tile = tl.sum(tl.where(m_r, g2 * xh2, 0.0), axis=0)
                if is_q:
                    tl.atomic_add(DWQ_ptr + offs_r, dw1_tile, mask=r_mask)
                    tl.atomic_add(DWQ_ptr + ROT_HALF + offs_r, dw2_tile, mask=r_mask)
                else:
                    tl.atomic_add(DWK_ptr + offs_r, dw1_tile, mask=r_mask)
                    tl.atomic_add(DWK_ptr + ROT_HALF + offs_r, dw2_tile, mask=r_mask)
            g1 = rstd[:, None] * (g1 * w1[None, :] - xh1 * inv_d_dot[:, None])
            g2 = rstd[:, None] * (g2 * w2[None, :] - xh2 * inv_d_dot[:, None])
        if PASS_DIM > 0:
            if ACCUM_DW:
                rot_dim_w: tl.constexpr = 2 * ROT_HALF
                dwp_tile = tl.sum(tl.where(m_p, gp * xhp, 0.0), axis=0)
                if is_q:
                    tl.atomic_add(DWQ_ptr + rot_dim_w + offs_p, dwp_tile, mask=p_mask)
                else:
                    tl.atomic_add(DWK_ptr + rot_dim_w + offs_p, dwp_tile, mask=p_mask)
            gp = rstd[:, None] * (gp * wp[None, :] - xhp * inv_d_dot[:, None])

    dqkv_base = DQKV_ptr + b * stride_qkv_b + offs_s[:, None] * stride_qkv_s + col_off
    out_dt = DQKV_ptr.dtype.element_ty
    if ROT_HALF > 0:
        tl.store(dqkv_base + offs_r[None, :], g1.to(out_dt), mask=m_r)
        tl.store(dqkv_base + ROT_HALF + offs_r[None, :], g2.to(out_dt), mask=m_r)
    if PASS_DIM > 0:
        rot_dim_o: tl.constexpr = 2 * ROT_HALF
        tl.store(dqkv_base + rot_dim_o + offs_p[None, :], gp.to(out_dt), mask=m_p)


def _qkv_qk_norm_rope_pytorch(
    qkv: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    partial_ratio: float = 1.0,
    eps: float = 1e-6,
    pos_offset: torch.Tensor = None,
):
    B, S, total_dim = qkv.shape
    head_dim = total_dim // (n_heads + 2 * n_kv_heads)
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    q, k, v = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)
    q = q.view(B, S, n_heads, head_dim).transpose(1, 2)
    k = k.view(B, S, n_kv_heads, head_dim).transpose(1, 2)
    v = v.view(B, S, n_kv_heads, head_dim).transpose(1, 2)
    if q_w is not None:
        qw = q_w if q_w.dtype == q.dtype else q_w.to(q.dtype)
        kw = k_w if k_w.dtype == k.dtype else k_w.to(k.dtype)
        q = torch.nn.functional.rms_norm(q, (head_dim,), qw, eps)
        k = torch.nn.functional.rms_norm(k, (head_dim,), kw, eps)

    rot_dim = (int(head_dim * partial_ratio) // 2) * 2
    if rot_dim > 0:
        half = rot_dim // 2
        max_seq = cos.size(2)
        if pos_offset is not None:
            r_idx = (pos_offset + torch.arange(S, device=q.device, dtype=pos_offset.dtype)).clamp(max=max_seq - 1)
            c = cos.index_select(2, r_idx)[:, :, :, :half].to(q.dtype)
            sn = sin.index_select(2, r_idx)[:, :, :, :half].to(q.dtype)
        else:
            c = cos[:, :, :S, :half].to(q.dtype)
            sn = sin[:, :, :S, :half].to(q.dtype)

        def _rot(t):
            t_r = t[..., :rot_dim]
            t1, t2 = t_r[..., :half], t_r[..., half:]
            o = torch.cat([t1 * c - t2 * sn, t1 * sn + t2 * c], dim=-1)
            return torch.cat([o, t[..., rot_dim:]], dim=-1) if rot_dim < head_dim else o

        q = _rot(q)
        k = _rot(k)
    return q, k, v


def _run_qkv_norm_rope_fwd(
    qkv: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    partial_ratio: float,
    eps: float,
    need_save_rstd: bool,
    pos_offset: torch.Tensor = None,
):
    qkv_c = qkv.contiguous()
    B, S, total_dim = qkv_c.shape
    head_dim = total_dim // (n_heads + 2 * n_kv_heads)
    rot_dim = (int(head_dim * partial_ratio) // 2) * 2
    rot_half = rot_dim // 2
    pass_dim = head_dim - rot_dim

    q = torch.empty((B, S, n_heads, head_dim), device=qkv.device, dtype=qkv.dtype).transpose(1, 2)
    k = torch.empty((B, S, n_kv_heads, head_dim), device=qkv.device, dtype=qkv.dtype).transpose(1, 2)
    v = torch.empty((B, S, n_kv_heads, head_dim), device=qkv.device, dtype=qkv.dtype).transpose(1, 2)

    has_norm = q_w is not None
    if need_save_rstd and has_norm:
        rstd = torch.empty((B, S, n_heads + n_kv_heads), device=qkv.device, dtype=torch.float32)
        s_rb, s_rs, s_rh = rstd.stride(0), rstd.stride(1), rstd.stride(2)
        save_rstd = True
    else:
        rstd = q
        s_rb, s_rs, s_rh = 0, 0, 0
        save_rstd = False

    qw_c = q_w.contiguous() if has_norm else q
    kw_c = k_w.contiguous() if has_norm else k
    cos_c = cos if cos.stride(3) == 1 else cos.contiguous()
    sin_c = sin if sin.stride(3) == 1 else sin.contiguous()
    has_pos = pos_offset is not None
    pos_in = pos_offset if has_pos else qkv_c

    block_s = 1 if S == 1 else (64 if S >= 64 else 16)
    block_half = triton.next_power_of_2(max(1, rot_half))
    block_pass = triton.next_power_of_2(max(1, pass_dim))
    block_d = triton.next_power_of_2(head_dim)
    n_warps = 2 if (block_s == 1 and head_dim <= 64) else 4
    grid = (B * triton.cdiv(S, block_s), n_heads + 2 * n_kv_heads)

    _qkv_norm_rope_fwd_kernel[grid](
        qkv_c, qw_c, kw_c, cos_c, sin_c, pos_in,
        q, k, v, rstd,
        B, S, cos_c.size(2),
        qkv_c.stride(0), qkv_c.stride(1),
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        cos_c.stride(2), s_rb, s_rs, s_rh,
        H_Q=n_heads, H_KV=n_kv_heads, HEAD_DIM=head_dim,
        ROT_HALF=rot_half, PASS_DIM=pass_dim,
        BLOCK_S=block_s, BLOCK_HALF=block_half, BLOCK_PASS=block_pass, BLOCK_D=block_d,
        HAS_NORM=has_norm, HAS_POS_OFFSET=has_pos, SAVE_RSTD=save_rstd, EPS=eps,
        num_warps=n_warps,
    )
    meta = (qkv_c, qw_c, kw_c, cos_c, sin_c, rstd if save_rstd else None, head_dim, rot_half, pass_dim, block_d)
    return q, k, v, meta


class TritonQKVQKNormRoPEFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkv: torch.Tensor,
        q_w: torch.Tensor,
        k_w: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        n_heads: int,
        n_kv_heads: int,
        partial_ratio: float,
        eps: float,
    ):
        has_norm = q_w is not None
        need_save_rstd = has_norm and (ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2])
        q, k, v, meta = _run_qkv_norm_rope_fwd(
            qkv, q_w, k_w, cos, sin, n_heads, n_kv_heads, partial_ratio, eps, need_save_rstd, pos_offset=None
        )
        qkv_c, qw_c, kw_c, cos_c, sin_c, rstd, head_dim, rot_half, pass_dim, block_d = meta
        ctx.save_for_backward(
            qkv_c if has_norm else None,
            qw_c if has_norm else None,
            kw_c if has_norm else None,
            cos_c if rot_half > 0 else None,
            sin_c if rot_half > 0 else None,
            rstd,
        )
        ctx.meta = (n_heads, n_kv_heads, head_dim, rot_half, pass_dim, block_d, has_norm, eps, cos_c.size(2), cos_c.stride(2))
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        qkv_c, qw_c, kw_c, cos_c, sin_c, rstd = ctx.saved_tensors
        n_heads, n_kv_heads, head_dim, rot_half, pass_dim, block_d, has_norm, eps, max_seq, stride_cos_s = ctx.meta

        needs_qkv = ctx.needs_input_grad[0]
        needs_qw = has_norm and ctx.needs_input_grad[1]
        needs_kw = has_norm and ctx.needs_input_grad[2]
        if not (needs_qkv or needs_qw or needs_kw):
            return (None,) * 9

        ref = dq if dq is not None else (dk if dk is not None else dv)
        B, _, S, _ = ref.shape
        dq = dq if dq is not None else torch.zeros((B, S, n_heads, head_dim), device=ref.device, dtype=ref.dtype).transpose(1, 2)
        dk = dk if dk is not None else torch.zeros((B, S, n_kv_heads, head_dim), device=ref.device, dtype=ref.dtype).transpose(1, 2)
        dv = dv if dv is not None else torch.zeros((B, S, n_kv_heads, head_dim), device=ref.device, dtype=ref.dtype).transpose(1, 2)
        if dq.stride(-1) != 1:
            dq = dq.contiguous()
        if dk.stride(-1) != 1:
            dk = dk.contiguous()
        if dv.stride(-1) != 1:
            dv = dv.contiguous()

        dqkv = torch.empty((B, S, (n_heads + 2 * n_kv_heads) * head_dim), device=ref.device, dtype=ref.dtype)
        accum_dw = bool(needs_qw or needs_kw)
        if has_norm:
            dwq = torch.zeros((head_dim,), device=ref.device, dtype=torch.float32) if accum_dw else dqkv
            dwk = torch.zeros((head_dim,), device=ref.device, dtype=torch.float32) if accum_dw else dqkv
            qkv_in = qkv_c
            s_qkv_b, s_qkv_s = qkv_in.stride(0), qkv_in.stride(1)
            qw_in, kw_in = qw_c, kw_c
            r_in = rstd
            s_rb, s_rs, s_rh = rstd.stride(0), rstd.stride(1), rstd.stride(2)
        else:
            dwq = dwk = qkv_in = qw_in = kw_in = r_in = dqkv
            s_qkv_b, s_qkv_s = dqkv.stride(0), dqkv.stride(1)
            s_rb = s_rs = s_rh = 0

        cos_in = cos_c if cos_c is not None else dqkv
        sin_in = sin_c if sin_c is not None else dqkv

        block_s = 1 if S == 1 else (64 if S >= 64 else 16)
        block_half = triton.next_power_of_2(max(1, rot_half))
        block_pass = triton.next_power_of_2(max(1, pass_dim))
        n_warps = 2 if (block_s == 1 and head_dim <= 64) else 4
        grid = (B * triton.cdiv(S, block_s), n_heads + 2 * n_kv_heads)

        _qkv_norm_rope_bwd_kernel[grid](
            dq, dk, dv, qkv_in, qw_in, kw_in, cos_in, sin_in, r_in,
            dqkv, dwq, dwk,
            B, S, max_seq,
            s_qkv_b, s_qkv_s,
            dq.stride(0), dq.stride(1), dq.stride(2), dq.stride(3),
            dk.stride(0), dk.stride(1), dk.stride(2), dk.stride(3),
            dv.stride(0), dv.stride(1), dv.stride(2), dv.stride(3),
            stride_cos_s, s_rb, s_rs, s_rh,
            H_Q=n_heads, H_KV=n_kv_heads, HEAD_DIM=head_dim,
            ROT_HALF=rot_half, PASS_DIM=pass_dim,
            BLOCK_S=block_s, BLOCK_HALF=block_half, BLOCK_PASS=block_pass, BLOCK_D=block_d,
            HAS_NORM=has_norm, ACCUM_DW=accum_dw, EPS=eps,
            num_warps=n_warps,
        )

        out_dwq = dwq.to(qw_c.dtype) if needs_qw else None
        out_dwk = dwk.to(kw_c.dtype) if needs_kw else None
        return dqkv if needs_qkv else None, out_dwq, out_dwk, None, None, None, None, None, None


def triton_qkv_qk_norm_rope(
    qkv: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    partial_ratio: float = 1.0,
    eps: float = 1e-6,
    pos_offset: torch.Tensor = None,
):
    """Fused QKV Split/Transpose + Opsiyonel QK-RMSNorm + Partial/Full RoPE (Training & Streaming)."""
    total_dim = qkv.size(-1)
    head_dim = total_dim // (n_heads + 2 * n_kv_heads)
    if (not qkv.is_cuda) or head_dim > 256:
        return _qkv_qk_norm_rope_pytorch(
            qkv, q_w, k_w, cos, sin, n_heads, n_kv_heads, partial_ratio, eps, pos_offset
        )

    if (pos_offset is not None) or (not torch.is_grad_enabled()):
        q, k, v, _ = _run_qkv_norm_rope_fwd(
            qkv, q_w, k_w, cos, sin, n_heads, n_kv_heads, partial_ratio, eps, False, pos_offset=pos_offset
        )
        return q, k, v

    return TritonQKVQKNormRoPEFunction.apply(
        qkv, q_w, k_w, cos, sin, n_heads, n_kv_heads, partial_ratio, eps
    )


@triton.jit
def _head_gate_transpose_fwd_kernel(
    ATTN_ptr, GATE_ptr, OUT_ptr,
    B, S, D_TOTAL,
    stride_ab, stride_ah, stride_as, stride_ad,
    stride_gb, stride_gs, stride_gh,
    stride_ob, stride_os,
    H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bs = tl.program_id(0)
    h = tl.program_id(1)
    n_s_blocks = tl.cdiv(S, BLOCK_S)
    b = pid_bs // n_s_blocks
    s_start = (pid_bs % n_s_blocks) * BLOCK_S
    offs_s = s_start + tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, BLOCK_D)
    s_mask = offs_s < S
    d_mask = offs_d < HEAD_DIM
    mask = s_mask[:, None] & d_mask[None, :]

    g_log = tl.load(GATE_ptr + b * stride_gb + offs_s * stride_gs + h * stride_gh, mask=s_mask, other=0.0).to(tl.float32)
    g = tl.sigmoid(g_log)
    a = tl.load(
        ATTN_ptr + b * stride_ab + h * stride_ah + offs_s[:, None] * stride_as + offs_d[None, :] * stride_ad,
        mask=mask, other=0.0,
    ).to(tl.float32)
    y = (a * g[:, None]).to(OUT_ptr.dtype.element_ty)
    tl.store(
        OUT_ptr + b * stride_ob + offs_s[:, None] * stride_os + h * HEAD_DIM + offs_d[None, :],
        y, mask=mask,
    )


@triton.jit
def _head_gate_transpose_bwd_kernel(
    DOUT_ptr, ATTN_ptr, GATE_ptr, DATTN_ptr, DGATE_ptr,
    B, S,
    stride_dob, stride_dos,
    stride_ab, stride_ah, stride_as, stride_ad,
    stride_gb, stride_gs, stride_gh,
    stride_dab, stride_dah, stride_das, stride_dad,
    stride_dgb, stride_dgs, stride_dgh,
    HEAD_DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bs = tl.program_id(0)
    h = tl.program_id(1)
    n_s_blocks = tl.cdiv(S, BLOCK_S)
    b = pid_bs // n_s_blocks
    s_start = (pid_bs % n_s_blocks) * BLOCK_S
    offs_s = s_start + tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, BLOCK_D)
    s_mask = offs_s < S
    d_mask = offs_d < HEAD_DIM
    mask = s_mask[:, None] & d_mask[None, :]

    g_log = tl.load(GATE_ptr + b * stride_gb + offs_s * stride_gs + h * stride_gh, mask=s_mask, other=0.0).to(tl.float32)
    g = tl.sigmoid(g_log)
    dy = tl.load(
        DOUT_ptr + b * stride_dob + offs_s[:, None] * stride_dos + h * HEAD_DIM + offs_d[None, :],
        mask=mask, other=0.0,
    ).to(tl.float32)
    a = tl.load(
        ATTN_ptr + b * stride_ab + h * stride_ah + offs_s[:, None] * stride_as + offs_d[None, :] * stride_ad,
        mask=mask, other=0.0,
    ).to(tl.float32)

    da = (dy * g[:, None]).to(DATTN_ptr.dtype.element_ty)
    tl.store(
        DATTN_ptr + b * stride_dab + h * stride_dah + offs_s[:, None] * stride_das + offs_d[None, :] * stride_dad,
        da, mask=mask,
    )
    dg_val = tl.sum(dy * a, axis=1) * g * (1.0 - g)
    tl.store(
        DGATE_ptr + b * stride_dgb + offs_s * stride_dgs + h * stride_dgh,
        dg_val.to(DGATE_ptr.dtype.element_ty), mask=s_mask,
    )


class TritonHeadGateTransposeFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_out: torch.Tensor, gate_logits: torch.Tensor):
        B, H, S, head_dim = attn_out.shape
        out = torch.empty((B, S, H * head_dim), device=attn_out.device, dtype=attn_out.dtype)
        block_s = 1 if S == 1 else (64 if S >= 64 else 16)
        block_d = triton.next_power_of_2(head_dim)
        n_warps = 2 if (block_s == 1 and head_dim <= 64) else 4
        grid = (B * triton.cdiv(S, block_s), H)
        _head_gate_transpose_fwd_kernel[grid](
            attn_out, gate_logits, out,
            B, S, H * head_dim,
            attn_out.stride(0), attn_out.stride(1), attn_out.stride(2), attn_out.stride(3),
            gate_logits.stride(0), gate_logits.stride(1), gate_logits.stride(2),
            out.stride(0), out.stride(1),
            H=H, HEAD_DIM=head_dim, BLOCK_S=block_s, BLOCK_D=block_d,
            num_warps=n_warps,
        )
        ctx.save_for_backward(attn_out, gate_logits)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        attn_out, gate_logits = ctx.saved_tensors
        B, H, S, head_dim = attn_out.shape
        dout_c = dout.contiguous()
        d_attn = torch.empty_like(attn_out)
        d_gate = torch.empty_like(gate_logits)
        block_s = 1 if S == 1 else (64 if S >= 64 else 16)
        block_d = triton.next_power_of_2(head_dim)
        n_warps = 2 if (block_s == 1 and head_dim <= 64) else 4
        grid = (B * triton.cdiv(S, block_s), H)
        _head_gate_transpose_bwd_kernel[grid](
            dout_c, attn_out, gate_logits, d_attn, d_gate,
            B, S,
            dout_c.stride(0), dout_c.stride(1),
            attn_out.stride(0), attn_out.stride(1), attn_out.stride(2), attn_out.stride(3),
            gate_logits.stride(0), gate_logits.stride(1), gate_logits.stride(2),
            d_attn.stride(0), d_attn.stride(1), d_attn.stride(2), d_attn.stride(3),
            d_gate.stride(0), d_gate.stride(1), d_gate.stride(2),
            HEAD_DIM=head_dim, BLOCK_S=block_s, BLOCK_D=block_d,
            num_warps=n_warps,
        )
        return d_attn if ctx.needs_input_grad[0] else None, d_gate if ctx.needs_input_grad[1] else None


def triton_head_gate_transpose(attn_out: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """Fused sigmoid(gate_logits) * attn_out + (B, H, S, D_h) -> (B, S, D)."""
    B, H, S, head_dim = attn_out.shape
    if (not attn_out.is_cuda) or head_dim > 256:
        gate = torch.sigmoid(gate_logits.float()).to(attn_out.dtype).transpose(1, 2).unsqueeze(-1)
        return (attn_out * gate).transpose(1, 2).contiguous().view(B, S, H * head_dim)
    if not torch.is_grad_enabled():
        out = torch.empty((B, S, H * head_dim), device=attn_out.device, dtype=attn_out.dtype)
        block_s = 1 if S == 1 else (64 if S >= 64 else 16)
        block_d = triton.next_power_of_2(head_dim)
        grid = (B * triton.cdiv(S, block_s), H)
        _head_gate_transpose_fwd_kernel[grid](
            attn_out, gate_logits, out,
            B, S, H * head_dim,
            attn_out.stride(0), attn_out.stride(1), attn_out.stride(2), attn_out.stride(3),
            gate_logits.stride(0), gate_logits.stride(1), gate_logits.stride(2),
            out.stride(0), out.stride(1),
            H=H, HEAD_DIM=head_dim, BLOCK_S=block_s, BLOCK_D=block_d,
            num_warps=2 if (block_s == 1 and head_dim <= 64) else 4,
        )
        return out
    return TritonHeadGateTransposeFunction.apply(attn_out, gate_logits)


@triton.jit
def _shortconv_step_k7_inplace_kernel(
    IN_ptr, HIST_ptr, W_ptr, OUT_ptr,
    D,
    stride_hk, stride_hd,
    stride_wd, stride_wk,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_d = pid * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs_d < D

    v = tl.load(IN_ptr + offs_d, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(IN_ptr + D + offs_d, mask=mask, other=0.0).to(tl.float32)

    h0 = tl.load(HIST_ptr + 0 * stride_hk + offs_d * stride_hd, mask=mask, other=0.0).to(tl.float32)
    h1 = tl.load(HIST_ptr + 1 * stride_hk + offs_d * stride_hd, mask=mask, other=0.0).to(tl.float32)
    h2 = tl.load(HIST_ptr + 2 * stride_hk + offs_d * stride_hd, mask=mask, other=0.0).to(tl.float32)
    h3 = tl.load(HIST_ptr + 3 * stride_hk + offs_d * stride_hd, mask=mask, other=0.0).to(tl.float32)
    h4 = tl.load(HIST_ptr + 4 * stride_hk + offs_d * stride_hd, mask=mask, other=0.0).to(tl.float32)
    h5 = tl.load(HIST_ptr + 5 * stride_hk + offs_d * stride_hd, mask=mask, other=0.0).to(tl.float32)

    w0 = tl.load(W_ptr + offs_d * stride_wd + 0 * stride_wk, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(W_ptr + offs_d * stride_wd + 1 * stride_wk, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(W_ptr + offs_d * stride_wd + 2 * stride_wk, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(W_ptr + offs_d * stride_wd + 3 * stride_wk, mask=mask, other=0.0).to(tl.float32)
    w4 = tl.load(W_ptr + offs_d * stride_wd + 4 * stride_wk, mask=mask, other=0.0).to(tl.float32)
    w5 = tl.load(W_ptr + offs_d * stride_wd + 5 * stride_wk, mask=mask, other=0.0).to(tl.float32)
    w6 = tl.load(W_ptr + offs_d * stride_wd + 6 * stride_wk, mask=mask, other=0.0).to(tl.float32)

    acc = h0 * w6 + h1 * w5 + h2 * w4 + h3 * w3 + h4 * w2 + h5 * w1 + v * w0
    silu_g = g * tl.sigmoid(g)
    y = (acc * silu_g).to(OUT_ptr.dtype.element_ty)
    tl.store(OUT_ptr + offs_d, y, mask=mask)

    hist_dt = HIST_ptr.dtype.element_ty
    tl.store(HIST_ptr + 0 * stride_hk + offs_d * stride_hd, h1.to(hist_dt), mask=mask)
    tl.store(HIST_ptr + 1 * stride_hk + offs_d * stride_hd, h2.to(hist_dt), mask=mask)
    tl.store(HIST_ptr + 2 * stride_hk + offs_d * stride_hd, h3.to(hist_dt), mask=mask)
    tl.store(HIST_ptr + 3 * stride_hk + offs_d * stride_hd, h4.to(hist_dt), mask=mask)
    tl.store(HIST_ptr + 4 * stride_hk + offs_d * stride_hd, h5.to(hist_dt), mask=mask)
    tl.store(HIST_ptr + 5 * stride_hk + offs_d * stride_hd, v.to(hist_dt), mask=mask)


@torch.no_grad()
def triton_shortconv_step_inplace(in_proj_out: torch.Tensor, hist: torch.Tensor, conv_w: torch.Tensor) -> torch.Tensor:
    """Tek-adım (B=1, S=1) ShortConv k=7 yerinde tampon kaydırma + konvolüsyon + SiLU gate."""
    B, S, two_D = in_proj_out.shape
    D = two_D // 2
    K = conv_w.size(1)
    if in_proj_out.is_cuda and B == 1 and S == 1 and K == 7:
        in_c = in_proj_out.contiguous()
        out = torch.empty((1, 1, D), device=in_c.device, dtype=in_c.dtype)
        block_d = 128
        grid = (triton.cdiv(D, block_d),)
        _shortconv_step_k7_inplace_kernel[grid](
            in_c, hist, conv_w, out,
            D,
            hist.stride(1), hist.stride(2),
            conv_w.stride(0), conv_w.stride(1),
            BLOCK_D=block_d,
            num_warps=4,
        )
        return out

    v, gate = in_proj_out.chunk(2, dim=-1)
    if hist.size(1) > 0:
        window = torch.cat([hist, v], dim=1)
        hist.copy_(window[:, 1:, :])
    else:
        window = v
    w_rev = conv_w.flip(1).transpose(0, 1).float().unsqueeze(0)
    acc = (window.float() * w_rev).sum(dim=1, keepdim=True)
    return (acc * torch.nn.functional.silu(gate.float())).to(in_proj_out.dtype)


@triton.jit
def _moe_step_single_up_kernel(
    X_ptr, W1_ptr, IDS_ptr, HBUF_ptr,
    D, H_exp,
    stride_w1e, stride_w1d, stride_w1h,
    BLOCK_D: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    k_idx = tl.program_id(0)
    pid_h = tl.program_id(1)
    e_idx = tl.load(IDS_ptr + k_idx).to(tl.int64)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = offs_h < H_exp

    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    w1_base = W1_ptr + e_idx * stride_w1e
    for d_start in range(0, D, BLOCK_D):
        offs_d = d_start + tl.arange(0, BLOCK_D)
        d_mask = offs_d < D
        x_vec = tl.load(X_ptr + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        w_tile = tl.load(
            w1_base + offs_d[:, None] * stride_w1d + offs_h[None, :] * stride_w1h,
            mask=d_mask[:, None] & h_mask[None, :], other=0.0,
        ).to(tl.float32)
        acc += tl.sum(x_vec[:, None] * w_tile, axis=0)

    h_val = (acc * tl.sigmoid(acc)).to(HBUF_ptr.dtype.element_ty)
    tl.store(HBUF_ptr + k_idx * H_exp + offs_h, h_val, mask=h_mask)


@triton.jit
def _moe_step_single_down_kernel(
    HBUF_ptr, W2_ptr, IDS_ptr, TW_ptr, OUT_ptr,
    H_exp, D,
    stride_w2e, stride_w2h, stride_w2d,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_d = tl.program_id(0)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = offs_d < D

    out_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for k_idx in range(0, TOP_K):
        e_idx = tl.load(IDS_ptr + k_idx).to(tl.int64)
        tw = tl.load(TW_ptr + k_idx).to(tl.float32)
        k_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        w2_base = W2_ptr + e_idx * stride_w2e
        for h_start in range(0, H_exp, BLOCK_H):
            offs_h = h_start + tl.arange(0, BLOCK_H)
            h_mask = offs_h < H_exp
            h_vec = tl.load(HBUF_ptr + k_idx * H_exp + offs_h, mask=h_mask, other=0.0).to(tl.float32)
            w_tile = tl.load(
                w2_base + offs_h[:, None] * stride_w2h + offs_d[None, :] * stride_w2d,
                mask=h_mask[:, None] & d_mask[None, :], other=0.0,
            ).to(tl.float32)
            k_acc += tl.sum(h_vec[:, None] * w_tile, axis=0)
        out_acc += tw * k_acc

    tl.store(OUT_ptr + offs_d, out_acc.to(OUT_ptr.dtype.element_ty), mask=d_mask)


@torch.no_grad()
def triton_moe_step_single(
    x: torch.Tensor,
    W1: torch.Tensor,
    W2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
) -> torch.Tensor:
    """Tek-adım B=1 S=1 Sparse MoE: seçili uzmanları W1/W2 kopyalamadan doğrudan çarpar."""
    _, _, D = x.shape
    K = topk_ids.numel()
    H_exp = W1.size(2)
    if x.is_cuda and x.size(0) == 1 and x.size(1) == 1:
        x_flat = x.reshape(D).contiguous()
        ids_c = topk_ids.reshape(K).contiguous()
        tw_c = topk_w.reshape(K).contiguous()
        h_buf = torch.empty((K, H_exp), device=x.device, dtype=x.dtype)
        out = torch.empty((1, 1, D), device=x.device, dtype=x.dtype)

        block_h = 64
        block_d = 64
        _moe_step_single_up_kernel[(K, triton.cdiv(H_exp, block_h))](
            x_flat, W1, ids_c, h_buf,
            D, H_exp,
            W1.stride(0), W1.stride(1), W1.stride(2),
            BLOCK_D=block_d, BLOCK_H=block_h,
            num_warps=4,
        )
        _moe_step_single_down_kernel[(triton.cdiv(D, block_d),)](
            h_buf, W2, ids_c, tw_c, out.reshape(D),
            H_exp, D,
            W2.stride(0), W2.stride(1), W2.stride(2),
            TOP_K=K, BLOCK_H=block_h, BLOCK_D=block_d,
            num_warps=4,
        )
        return out

    W1_sel = W1[topk_ids]
    W2_sel = W2[topk_ids]
    x_exp = x[0].unsqueeze(0).expand(K, 1, D)
    h_exp = torch.nn.functional.silu(torch.bmm(x_exp, W1_sel))
    y_exp = torch.bmm(h_exp, W2_sel).squeeze(1)
    return (y_exp * topk_w.unsqueeze(-1)).sum(dim=0).view(1, 1, D)


# =========================================================
# 11. HARDWARE-AWARE ROWWISE FP8 TRAINING (E4M3 Fwd + E5M2 Bwd)
# =========================================================
_TORCH_FP8_CAP_CACHE = {}
_FP8_E4M3_MAX = 448.0
_FP8_E5M2_MAX = 57344.0


def detect_torch_fp8_mode(device=None, requested: str = "auto") -> str:
    """Donanim-algilamali PyTorch FP8 modu: SM>=8.9'da donanim FP8 (_scaled_mm), SM<8.9/CPU'da auto='off'."""
    req = str(requested).lower().strip()
    if req in ("off", "false", "0", "none"):
        return "off"
    has_fp8_dtypes = hasattr(torch, "float8_e4m3fn") and hasattr(torch, "float8_e5m2")
    if not has_fp8_dtypes:
        return "off"
    if req == "emulate":
        return "emulate"
    if req not in ("auto", "on", "true", "1"):
        raise ValueError(f"Gecersiz fp8 modu: {requested!r} ('auto', 'on', 'off', 'emulate' olmali)")

    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    key = (dev.type, dev.index)
    hw_mode = _TORCH_FP8_CAP_CACHE.get(key)
    if hw_mode is None:
        hw_mode = "off"
        if dev.type == "cuda" and torch.cuda.is_available() and hasattr(torch, "_scaled_mm"):
            try:
                cap = torch.cuda.get_device_capability(dev)
            except Exception:
                cap = (0, 0)
            if cap >= (8, 9):
                a4 = torch.zeros((16, 16), device=dev, dtype=torch.float8_e4m3fn)
                a5 = torch.zeros((16, 16), device=dev, dtype=torch.float8_e5m2)
                b_col = torch.zeros((16, 16), device=dev, dtype=torch.float8_e4m3fn).t()
                sr_a = torch.ones((16, 1), device=dev, dtype=torch.float32)
                sr_b = torch.ones((1, 16), device=dev, dtype=torch.float32)
                st = torch.ones((1,), device=dev, dtype=torch.float32)
                try:
                    torch._scaled_mm(a4, b_col, scale_a=sr_a, scale_b=sr_b, out_dtype=torch.bfloat16, use_fast_accum=False)
                    torch._scaled_mm(a5, b_col, scale_a=sr_a, scale_b=sr_b, out_dtype=torch.bfloat16, use_fast_accum=False)
                    hw_mode = "hw_rowwise"
                except RuntimeError:
                    try:
                        torch._scaled_mm(a4, b_col, scale_a=st, scale_b=st, out_dtype=torch.bfloat16, use_fast_accum=False)
                        torch._scaled_mm(a5, b_col, scale_a=st, scale_b=st, out_dtype=torch.bfloat16, use_fast_accum=False)
                        hw_mode = "hw_tensorwise"
                    except RuntimeError:
                        hw_mode = "off"
        _TORCH_FP8_CAP_CACHE[key] = hw_mode

    if req == "auto":
        return hw_mode
    return hw_mode if hw_mode != "off" else "emulate"


def _quantize_fp8_rowwise(t_2d: torch.Tensor, fp8_dtype, fp8_max: float):
    tf = t_2d.float()
    scale = (tf.abs().amax(dim=-1, keepdim=True) / fp8_max).clamp(min=1e-12)
    q = (tf / scale).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    return q, scale


def _quantize_fp8_tensorwise(t_2d: torch.Tensor, fp8_dtype, fp8_max: float):
    tf = t_2d.float()
    scale = (tf.abs().amax() / fp8_max).clamp(min=1e-12).reshape(1)
    q = (tf / scale).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    return q, scale


def _scaled_fp8_mm_2d(
    a_2d: torch.Tensor,
    b_rowmajor_2d: torch.Tensor,
    a_dtype,
    a_max: float,
    b_dtype,
    b_max: float,
    out_dtype: torch.dtype,
    mode: str,
    use_fast_accum: bool = False,
) -> torch.Tensor:
    """Computes a_2d @ b_rowmajor_2d.T using FP8 scaling (rowwise E4M3/E5M2)."""
    if mode == "hw_rowwise":
        a_q, sa = _quantize_fp8_rowwise(a_2d, a_dtype, a_max)
        b_q, sb = _quantize_fp8_rowwise(b_rowmajor_2d, b_dtype, b_max)
        return torch._scaled_mm(
            a_q, b_q.t(), scale_a=sa, scale_b=sb.t(), out_dtype=out_dtype, use_fast_accum=use_fast_accum
        )
    if mode == "hw_tensorwise":
        a_q, sa = _quantize_fp8_tensorwise(a_2d, a_dtype, a_max)
        b_q, sb = _quantize_fp8_tensorwise(b_rowmajor_2d, b_dtype, b_max)
        return torch._scaled_mm(
            a_q, b_q.t(), scale_a=sa, scale_b=sb, out_dtype=out_dtype, use_fast_accum=use_fast_accum
        )
    # "emulate": birebir rowwise E4M3/E5M2 dinamik araligi ve mantissa yuvarlama davranisi
    a_q, sa = _quantize_fp8_rowwise(a_2d, a_dtype, a_max)
    b_q, sb = _quantize_fp8_rowwise(b_rowmajor_2d, b_dtype, b_max)
    return ((a_q.float() * sa) @ (b_q.float() * sb).t()).to(out_dtype)


class FP8RowwiseLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, mode: str):
        x_2d = x.reshape(-1, x.size(-1)).contiguous()
        w_2d = weight.contiguous()
        y_2d = _scaled_fp8_mm_2d(
            x_2d, w_2d,
            torch.float8_e4m3fn, _FP8_E4M3_MAX,
            torch.float8_e4m3fn, _FP8_E4M3_MAX,
            x.dtype, mode, use_fast_accum=False,
        )
        if bias is not None:
            y_2d = y_2d + bias.to(y_2d.dtype)
        y = y_2d.reshape(*x.shape[:-1], weight.size(0))
        ctx.save_for_backward(x_2d, w_2d)
        ctx.x_shape = x.shape
        ctx.has_bias = bias is not None
        ctx.mode = mode
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w_2d = ctx.saved_tensors
        mode = ctx.mode
        dy_2d = grad_out.reshape(-1, grad_out.size(-1)).contiguous()

        dx = None
        if ctx.needs_input_grad[0]:
            w_t = w_2d.t().contiguous()
            dx_2d = _scaled_fp8_mm_2d(
                dy_2d, w_t,
                torch.float8_e5m2, _FP8_E5M2_MAX,
                torch.float8_e4m3fn, _FP8_E4M3_MAX,
                x_2d.dtype, mode, use_fast_accum=False,
            )
            dx = dx_2d.reshape(ctx.x_shape)

        dw = None
        if ctx.needs_input_grad[1]:
            dy_t = dy_2d.t().contiguous()
            x_t = x_2d.t().contiguous()
            dw = _scaled_fp8_mm_2d(
                dy_t, x_t,
                torch.float8_e5m2, _FP8_E5M2_MAX,
                torch.float8_e4m3fn, _FP8_E4M3_MAX,
                w_2d.dtype, mode, use_fast_accum=False,
            )

        db = dy_2d.sum(dim=0).to(grad_out.dtype) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
        return dx, dw, db, None


def fp8_rowwise_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor = None,
    mode: str = "auto",
) -> torch.Tensor:
    """Donanim-algilamali Rowwise FP8 Linear: Fwd E4M3 x E4M3, Bwd E5M2 x E4M3."""
    eff_mode = mode if mode in ("off", "hw_rowwise", "hw_tensorwise", "emulate") else detect_torch_fp8_mode(x.device, mode)
    if eff_mode == "off":
        return torch.nn.functional.linear(x, weight, bias)
    in_f = x.size(-1)
    m = x.numel() // in_f
    n = weight.size(0)
    if m < 16 or in_f < 16 or n < 16 or (m % 16 != 0) or (in_f % 16 != 0) or (n % 16 != 0):
        return torch.nn.functional.linear(x, weight, bias)
    return FP8RowwiseLinearFunction.apply(x, weight, bias, eff_mode)
