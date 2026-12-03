"""
TAI-SLM Çift Yönlü Lossless Checkpoint Çevirici (JAX .npz <-> PyTorch .pt)
- BF16 ağırlıkları `ml_dtypes` gerektirmeden uint16 bit-görünümü ile kayıpsız taşır.
- Katlanmamış ve katlanmış (3->2 folded) v1.1 / v2 (1-stage & 2-stage) modelleri
  `load_state_dict(..., strict=True)` ile birebir destekler.
"""

import argparse
import json
import os
import numpy as np
import jax
import jax.numpy as jnp

from .jax_slm import _coerce_cfg


def _flatten_tree(tree, prefix=""):
    flat = {}
    if isinstance(tree, dict):
        for k, v in tree.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            flat.update(_flatten_tree(v, sub))
    else:
        flat[prefix] = tree
    return flat


def _unflatten_tree(flat: dict) -> dict:
    root = {}
    for dotted_key, val in flat.items():
        parts = dotted_key.split(".")
        cur = root
        for part in parts[:-1]:
            if part not in cur:
                cur[part] = {}
            cur = cur[part]
        cur[parts[-1]] = val
    return root


def _jax_to_np_serializable(arr):
    arr = jax.device_get(arr)
    if arr.dtype == jnp.bfloat16:
        u16 = jax.lax.bitcast_convert_type(jnp.asarray(arr), jnp.uint16)
        return np.asarray(jax.device_get(u16), dtype=np.uint16), True
    return np.asarray(arr), False


def _np_to_jax(arr: np.ndarray, is_bf16: bool):
    if is_bf16:
        return jax.lax.bitcast_convert_type(jnp.asarray(arr.astype(np.uint16)), jnp.bfloat16)
    return jnp.asarray(arr)


def save_jax_checkpoint(
    path: str,
    arch: str,
    cfg,
    params: dict,
    state: dict,
    folded: bool = True,
    dataset: str = "",
    fp4_qad: bool = False,
    opt_state: dict = None,
    train_state: dict = None,
):
    cfg_obj = _coerce_cfg(arch, cfg)
    flat_p = _flatten_tree(params)
    flat_s = _flatten_tree(state)

    arrays = {}
    bf16_keys = []
    param_keys = []
    state_keys = []
    opt_keys = []

    for k, v in flat_p.items():
        np_arr, is_b16 = _jax_to_np_serializable(v)
        arrays[f"param::{k}"] = np_arr
        param_keys.append(k)
        if is_b16:
            bf16_keys.append(f"param::{k}")

    for k, v in flat_s.items():
        np_arr, is_b16 = _jax_to_np_serializable(v)
        arrays[f"state::{k}"] = np_arr
        state_keys.append(k)
        if is_b16:
            bf16_keys.append(f"state::{k}")

    opt_step = None
    if opt_state is not None:
        opt_step = int(jax.device_get(opt_state["step"]))
        flat_o = _flatten_tree(opt_state["pstate"])
        for k, v in flat_o.items():
            np_arr, is_b16 = _jax_to_np_serializable(v)
            arrays[f"opt::{k}"] = np_arr
            opt_keys.append(k)
            if is_b16:
                bf16_keys.append(f"opt::{k}")

    meta = {
        "arch": "v2" if str(arch).lower().strip() in ("v2", "v2.0", "2") else "v1",
        "config": cfg_obj.to_dict(),
        "folded": bool(folded),
        "dataset": dataset,
        "fp4_qad": bool(fp4_qad),
        "param_keys": param_keys,
        "state_keys": state_keys,
        "bf16_keys": bf16_keys,
    }
    if opt_state is not None:
        meta["opt_step"] = opt_step
        meta["opt_keys"] = opt_keys
    if train_state is not None:
        meta["train_state"] = train_state

    arrays["__meta__"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)

    abs_path = os.path.abspath(path)
    out_dir = os.path.dirname(abs_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp_path = f"{abs_path}.tmp"
    try:
        with open(tmp_path, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, abs_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def load_jax_checkpoint(path: str):
    load_path = path if os.path.exists(path) or not os.path.exists(f"{path}.npz") else f"{path}.npz"
    with np.load(load_path, allow_pickle=False) as data:
        meta = json.loads(bytes(data["__meta__"].tolist()).decode("utf-8"))
        bf16_set = set(meta.get("bf16_keys", []))

        flat_p = {}
        for k in meta["param_keys"]:
            store_k = f"param::{k}"
            flat_p[k] = _np_to_jax(data[store_k], store_k in bf16_set)

        flat_s = {}
        for k in meta["state_keys"]:
            store_k = f"state::{k}"
            flat_s[k] = _np_to_jax(data[store_k], store_k in bf16_set)

        opt_state = None
        if "opt_keys" in meta:
            flat_o = {}
            for k in meta["opt_keys"]:
                store_k = f"opt::{k}"
                flat_o[k] = _np_to_jax(data[store_k], store_k in bf16_set)
            opt_state = {
                "step": jnp.asarray(int(meta.get("opt_step", 0)), dtype=jnp.int32),
                "pstate": _unflatten_tree(flat_o),
            }

    arch = meta["arch"]
    cfg = _coerce_cfg(arch, meta["config"])
    return {
        "arch": arch,
        "config": cfg,
        "params": _unflatten_tree(flat_p),
        "state": _unflatten_tree(flat_s),
        "folded": meta.get("folded", False),
        "dataset": meta.get("dataset", ""),
        "fp4_qad": meta.get("fp4_qad", False),
        "opt_state": opt_state,
        "train_state": meta.get("train_state"),
    }


def _jax_to_torch_tensor(arr):
    import torch

    arr_dev = jax.device_get(arr)
    if arr_dev.dtype == jnp.bfloat16:
        u16 = np.asarray(jax.device_get(jax.lax.bitcast_convert_type(jnp.asarray(arr_dev), jnp.uint16)), dtype=np.uint16)
        return torch.from_numpy(u16.copy()).view(torch.bfloat16)
    return torch.from_numpy(np.asarray(arr_dev).copy())


def _torch_to_jax_array(tensor):
    import torch

    t = tensor.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        u16 = t.view(torch.uint16).numpy()
        return jax.lax.bitcast_convert_type(jnp.asarray(u16), jnp.bfloat16)
    return jnp.asarray(t.numpy())


def jax_to_torch_state_dict(arch: str, params: dict, state: dict, cfg) -> dict:
    """JAX (params, state) -> PyTorch TAISLM / TAISLMv2 strict=True uyumlu state_dict."""
    cfg_obj = _coerce_cfg(arch, cfg)
    ver = "v2" if str(arch).lower().strip() in ("v2", "v2.0", "2") else "v1"
    flat_p = _flatten_tree(params)
    flat_s = _flatten_tree(state)

    sd = {k: _jax_to_torch_tensor(v) for k, v in flat_p.items()}
    if ver == "v1":
        sd["core.moe.expert_bias"] = _jax_to_torch_tensor(flat_s["core.moe.expert_bias"]).float()
        return sd

    num_stages = len(cfg_obj.target_ratios)
    inner_prefix = "stage." + ("inner." * num_stages)
    for k, t in list(sd.items()):
        if k.startswith(inner_prefix):
            sd["backbone." + k[len(inner_prefix):]] = t

    bias_t = _jax_to_torch_tensor(flat_s["backbone.core.moe.expert_bias"]).float()
    sd["backbone.core.moe.expert_bias"] = bias_t
    sd[inner_prefix + "core.moe.expert_bias"] = bias_t
    if cfg_obj.num_core_layers > 1:
        for i in range(cfg_obj.num_core_layers - 1):
            ek = f"extra_cores.{i}.moe.expert_bias"
            eb = _jax_to_torch_tensor(flat_s[f"backbone.{ek}"]).float()
            sd[f"backbone.{ek}"] = eb
            sd[inner_prefix + ek] = eb
    return sd


def torch_to_jax_params(arch: str, state_dict: dict, cfg):
    """PyTorch TAISLM / TAISLMv2 state_dict -> JAX (params, state)."""
    cfg_obj = _coerce_cfg(arch, cfg)
    ver = "v2" if str(arch).lower().strip() in ("v2", "v2.0", "2") else "v1"

    flat_p = {}
    if ver == "v1":
        for k, t in state_dict.items():
            if k == "core.moe.expert_bias":
                continue
            flat_p[k] = _torch_to_jax_array(t)
        bias_arr = _torch_to_jax_array(state_dict["core.moe.expert_bias"]).astype(jnp.float32)
        state = {
            "core": {
                "moe": {
                    "expert_bias": bias_arr,
                    "last_expert_load": jnp.full(
                        (cfg_obj.num_experts,), cfg_obj.top_k / float(cfg_obj.num_experts), dtype=jnp.float32
                    ),
                }
            }
        }
        return _unflatten_tree(flat_p), state

    num_stages = len(cfg_obj.target_ratios)
    inner_prefix = "stage." + ("inner." * num_stages)
    bias_key_main = "backbone.core.moe.expert_bias"
    bias_key_alt = inner_prefix + "core.moe.expert_bias"
    extra_bias_keys = {
        inner_prefix + f"extra_cores.{i}.moe.expert_bias"
        for i in range(max(0, cfg_obj.num_core_layers - 1))
    }

    for k, t in state_dict.items():
        if k.startswith("backbone.") or k in (bias_key_main, bias_key_alt) or k in extra_bias_keys:
            continue
        flat_p[k] = _torch_to_jax_array(t)

    def _make_moe_s(bias_t):
        return {
            "expert_bias": _torch_to_jax_array(bias_t).astype(jnp.float32),
            "last_expert_load": jnp.full(
                (cfg_obj.num_experts,), cfg_obj.top_k / float(cfg_obj.num_experts), dtype=jnp.float32
            ),
        }

    bias_src = state_dict.get(bias_key_main, state_dict.get(bias_key_alt))
    bb_state = {"core": {"moe": _make_moe_s(bias_src)}}
    if cfg_obj.num_core_layers > 1:
        extra_s = {}
        for i in range(cfg_obj.num_core_layers - 1):
            ek = f"extra_cores.{i}.moe.expert_bias"
            esrc = state_dict.get(f"backbone.{ek}", state_dict.get(inner_prefix + ek))
            extra_s[str(i)] = {"moe": _make_moe_s(esrc)}
        bb_state["extra_cores"] = extra_s
    return _unflatten_tree(flat_p), {"backbone": bb_state}


def main():
    p = argparse.ArgumentParser(description="TAI-SLM JAX (.npz) <-> PyTorch (.pt) Checkpoint Çevirici")
    p.add_argument("--in", dest="inp", required=True, help="Girdi .npz veya .pt dosyası")
    p.add_argument("--out", required=True, help="Çıktı .pt veya .npz dosyası")
    args = p.parse_args()

    in_ext = os.path.splitext(args.inp)[1].lower()
    out_ext = os.path.splitext(args.out)[1].lower()

    if in_ext == ".npz" and out_ext in (".pt", ".pth"):
        import torch

        jckpt = load_jax_checkpoint(args.inp)
        sd = jax_to_torch_state_dict(jckpt["arch"], jckpt["params"], jckpt["state"], jckpt["config"])
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        torch.save({
            "arch": jckpt["arch"],
            "model": sd,
            "folded": jckpt["folded"],
            "dataset": jckpt["dataset"],
            "config": jckpt["config"].to_dict(),
        }, args.out)
        print(f"Çevrildi: {args.inp} -> {args.out} ({jckpt['arch']}, folded={jckpt['folded']}, {len(sd)} tensör)")
    elif in_ext in (".pt", ".pth") and out_ext == ".npz":
        import torch

        ckpt = torch.load(args.inp, map_location="cpu", weights_only=False)
        arch = ckpt.get("arch", "v1")
        cfg = dict(ckpt["config"])
        if arch == "v2":
            if "chunk_mtp_weight" not in cfg and not any(k.startswith("chunk_mtp_") for k in ckpt["model"]):
                cfg["chunk_mtp_weight"] = 0.0
            if "use_second_conv" not in cfg and any(".core.conv2." in k for k in ckpt["model"]):
                cfg["use_second_conv"] = True
            if "use_cross_pass_gate" not in cfg and any(".core.cross_pass_gate." in k for k in ckpt["model"]):
                cfg["use_cross_pass_gate"] = True
            if "use_post_norm" not in cfg and any(".post_norm1." in k for k in ckpt["model"]):
                cfg["use_post_norm"] = True
            if "use_foldable_ffn" not in cfg and any(".ffn.w2." in k for k in ckpt["model"]):
                cfg["use_foldable_ffn"] = True
            if "use_qk_norm" not in cfg and any(".q_norm." in k for k in ckpt["model"]):
                cfg["use_qk_norm"] = True
        params, state = torch_to_jax_params(arch, ckpt["model"], cfg)
        save_jax_checkpoint(
            args.out, arch=arch, cfg=cfg, params=params, state=state,
            folded=ckpt.get("folded", True), dataset=ckpt.get("dataset", ""),
        )
        print(f"Çevrildi: {args.inp} -> {args.out} ({arch}, folded={ckpt.get('folded', True)})")
    else:
        raise ValueError(f"Desteklenmeyen dönüşüm: {in_ext} -> {out_ext} (.npz <-> .pt beklenir)")


if __name__ == "__main__":
    main()
