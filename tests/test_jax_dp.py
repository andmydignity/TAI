"""
TAI-SLM JAX Çoklu-Cihaz Data Parallel (`jax.shard_map` + `donate_argnums`) Doğrulama Testi:
1. 8 sanal CPU cihazında (`XLA_FLAGS=--xla_force_host_platform_device_count=8`) 8x DP vs 1-cihaz paritesi (`grad_accum=1` & `grad_accum=2`) + sıfır ağırlık kayması (cross-chip drift = 0).
2. 8 cihazda uçtan uca `train()` + checkpoint/resume (`.npz`, `opt_state`) + canlı MoE yük loglama + `generate_jax`.
3. 8 cihazda `--fold` (`3->2` katlama) uçtan uca doğrulaması.
4. `--jax-devices` ve batch bölünebilirlik koruma kontrolleri.
"""

import json
import os
import subprocess
import sys
import tempfile

if os.environ.get("_TAI_DP_8DEV") != "1":
    import jax

    if len(jax.devices()) < 8:
        env = os.environ.copy()
        cur_flags = env.get("XLA_FLAGS", "")
        env["XLA_FLAGS"] = f"{cur_flags} --xla_force_host_platform_device_count=8".strip()
        env["_TAI_DP_8DEV"] = "1"
        raise SystemExit(subprocess.run([sys.executable, os.path.abspath(__file__)], env=env).returncode)

import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tai_slm import StreamByteSource, TrainConfig, train
from tai_slm.ckpt_convert import load_jax_checkpoint
from tai_slm.jax_slm import (
    JaxV2Config,
    apply_jax_model,
    init_jax_model,
    init_muon_hybrid_state,
    make_fsdp_sharding_mask,
    muon_hybrid_step,
    update_moe_biases_jax,
)


def _tree_max_abs_diff(t1, t2) -> float:
    return max(
        float(np.max(np.abs(np.asarray(jax.device_get(a), dtype=np.float32) - np.asarray(jax.device_get(b), dtype=np.float32))))
        for a, b in zip(jax.tree_util.tree_leaves(t1), jax.tree_util.tree_leaves(t2))
    )


def _assert_zero_cross_chip_drift(tree, label: str) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        shards = leaf.addressable_shards
        assert len(shards) == 8, f"{label}: beklenen 8 shard, bulunan {len(shards)}"
        ref = np.asarray(jax.device_get(shards[0].data))
        for i, sh in enumerate(shards[1:], start=1):
            cur = np.asarray(jax.device_get(sh.data))
            assert np.array_equal(ref, cur), f"{label}: shard {i} ile shard 0 farklı (cross-chip drift!)"


def test_dp_step_parity():
    print(f"=== 1. TEST: 8-Cihaz shard_map DP vs 1-Cihaz Adım Paritesi (devices={len(jax.devices())}) ===")
    devs = jax.devices()
    assert len(devs) == 8
    d0 = devs[0]
    mesh = Mesh(np.array(devs), ("dp",))
    rep = NamedSharding(mesh, P())
    dp_sh_1 = NamedSharding(mesh, P("dp", None))
    dp_sh_ga = NamedSharding(mesh, P(None, "dp", None))

    cfg = JaxV2Config(
        seq_len=64,
        d_local=64,
        d_global=64,
        n_heads=4,
        d_expert=128,
        num_experts=4,
        num_core_layers=2,
        chunk_mtp_weight=0.20,
    )
    (p0, s0), cfg = init_jax_model("v2", cfg, jax.random.PRNGKey(0), dtype=jnp.bfloat16)
    o0 = init_muon_hybrid_state(p0)

    rng = np.random.default_rng(17)
    import inspect
    _shard_map = getattr(jax, "shard_map", None)
    if _shard_map is None:
        from jax.experimental.shard_map import shard_map as _shard_map
    _smap_params = inspect.signature(_shard_map).parameters
    _smap_kw = (
        {"check_vma": False}
        if "check_vma" in _smap_params
        else ({"check_rep": False} if "check_rep" in _smap_params else {})
    )

    for ga in (1, 2):
        shape = (8, 64) if ga == 1 else (ga, 8, 64)
        xb_np = rng.integers(0, 256, size=shape, dtype=np.int32)
        yb_np = rng.integers(0, 256, size=shape, dtype=np.int32)

        def _local_grads(pr, st, x_in, y_in):
            def _micro(p_cur, xm, ym):
                _, tot, ml, aux = apply_jax_model(
                    "v2", p_cur, st, cfg, xm, targets=ym, alpha=0.0, use_mtp=True, return_loop_probs=True, return_logits=False
                )
                return tot, (ml, aux)

            if ga == 1:
                (_, (ml, aux)), g = jax.value_and_grad(_micro, has_aux=True)(pr, x_in, y_in)
                return g, ml, aux
            init_g = jax.tree_util.tree_map(jnp.zeros_like, pr)
            init_ml = jnp.asarray(0.0, dtype=jnp.float32)
            init_ld = jnp.zeros((cfg.num_experts,), dtype=jnp.float32)
            init_ald = jnp.zeros((cfg.num_core_layers, cfg.num_experts), dtype=jnp.float32)

            def _body(carry, xy):
                ga_g, ga_ml, ga_ld, ga_ald = carry
                xm, ym = xy
                (_, (ml_m, aux_m)), gm = jax.value_and_grad(_micro, has_aux=True)(pr, xm, ym)
                return (
                    jax.tree_util.tree_map(lambda a, b: a + b, ga_g, gm),
                    ga_ml + ml_m,
                    ga_ld + aux_m["avg_expert_load"],
                    ga_ald + aux_m["all_expert_loads"],
                ), aux_m

            (g_s, ml_s, ld_s, ald_s), aux_all = jax.lax.scan(_body, (init_g, init_ml, init_ld, init_ald), (x_in, y_in))
            inv = jnp.asarray(1.0 / float(ga), dtype=jnp.float32)
            aux = jax.tree_util.tree_map(lambda a: a[-1], aux_all)
            aux["avg_expert_load"] = ld_s * inv
            aux["all_expert_loads"] = ald_s * inv
            return jax.tree_util.tree_map(lambda g: (g.astype(jnp.float32) * inv).astype(g.dtype), g_s), ml_s * inv, aux

        @jax.jit
        def _step_1d(p, s, o, xb, yb, k):
            g, ml, aux = _local_grads(p, s, xb, yb)
            np_, no_ = muon_hybrid_step(p, g, o, jnp.asarray(1.0, dtype=jnp.float32), k)
            ns_ = update_moe_biases_jax("v2", s, aux["avg_expert_load"], cfg, bias_lr=5e-3, all_loads=aux["all_expert_loads"])
            return np_, ns_, no_, ml, aux, g

        in_xy = dp_sh_1 if ga == 1 else dp_sh_ga
        in_spec = P("dp", None) if ga == 1 else P(None, "dp", None)

        @jax.jit(donate_argnums=(0, 1, 2))
        def _step_8d(p, s, o, xb, yb, k):
            def _dp(pl, sl, xbl, ybl):
                g_l, ml_l, aux_l = _local_grads(pl, sl, xbl, ybl)
                return jax.lax.pmean(g_l, "dp"), jax.lax.pmean(ml_l, "dp"), jax.tree_util.tree_map(lambda a: jax.lax.pmean(a, "dp"), aux_l)

            g, ml, aux = _shard_map(_dp, mesh=mesh, in_specs=(P(), P(), in_spec, in_spec), out_specs=(P(), P(), P()), **_smap_kw)(p, s, xb, yb)
            np_, no_ = muon_hybrid_step(p, g, o, jnp.asarray(1.0, dtype=jnp.float32), k)
            ns_ = update_moe_biases_jax("v2", s, aux["avg_expert_load"], cfg, bias_lr=5e-3, all_loads=aux["all_expert_loads"])
            return np_, ns_, no_, ml, aux, g

        (p0, s0), cfg_ga = init_jax_model("v2", cfg, jax.random.PRNGKey(0), dtype=jnp.bfloat16)
        o0 = init_muon_hybrid_state(p0)

        p1, s1, o1, ml1, aux1, g1 = _step_1d(*jax.device_put((p0, s0, o0, xb_np, yb_np, jax.random.PRNGKey(9)), d0))
        p_c, s_c, o_c = jax.tree_util.tree_map(lambda a: jnp.array(a, copy=True), (p0, s0, o0))
        p_dp, s_dp, o_dp, k_dp = jax.device_put((p_c, s_c, o_c, jax.random.PRNGKey(9)), rep)
        xb_dp, yb_dp = jax.device_put((xb_np, yb_np), in_xy)
        p8, s8, o8, ml8, aux8, g8 = _step_8d(p_dp, s_dp, o_dp, xb_dp, yb_dp, k_dp)

        ml_diff = abs(float(jax.device_get(ml1)) - float(jax.device_get(ml8)))
        lm_grad_diff = _tree_max_abs_diff(g1["lm_head"]["weight"], g8["lm_head"]["weight"])
        max_grad_diff = _tree_max_abs_diff(g1, g8)
        g1_norm = np.sqrt(sum(float(np.sum(np.asarray(jax.device_get(a), dtype=np.float32) ** 2)) for a in jax.tree_util.tree_leaves(g1)))
        g8_norm = np.sqrt(sum(float(np.sum(np.asarray(jax.device_get(a), dtype=np.float32) ** 2)) for a in jax.tree_util.tree_leaves(g8)))
        grad_norm_ratio = g8_norm / max(g1_norm, 1e-12)
        w_diff = _tree_max_abs_diff(p1, p8)
        load_diff = _tree_max_abs_diff(aux1["all_expert_loads"], aux8["all_expert_loads"])
        _assert_zero_cross_chip_drift(p8, f"params(ga={ga})")
        _assert_zero_cross_chip_drift(s8, f"state(ga={ga})")
        _assert_zero_cross_chip_drift(o8, f"opt(ga={ga})")
        print(
            f"  ga={ga} | ml_diff={ml_diff:.2e} | lm_grad={lm_grad_diff:.2e} | max_grad={max_grad_diff:.2e} | "
            f"g_ratio={grad_norm_ratio:.4f} | w_diff={w_diff:.2e} | load_diff={load_diff:.2e} | drift=0"
        )
        assert (
            0.99 < grad_norm_ratio < 1.01
            and ml_diff < 1e-4
            and lm_grad_diff < 1e-3
            and max_grad_diff < 1e-2
            and w_diff < 2e-2
            and load_diff < 1.5e-2
        )
    print()


def test_dp_e2e_train_ckpt_resume_and_fold():
    print("=== 2. TEST: 8-Cihaz E2E train() + Checkpoint/Resume + Fold ===")
    docs = [f"Once upon a time #{i}, a curious bird sang in the tall oak tree.\n" for i in range(600)]

    common_kw = dict(
        backend="jax",
        model="v2",
        seq_len=64,
        d_local=64,
        d_global=64,
        n_heads=4,
        d_expert=128,
        num_experts=4,
        num_core_layers=2,
        eval_iters=1,
        seed=42,
        fp8="auto",
    )

    with tempfile.TemporaryDirectory() as td:
        # 2a) 1-cihaz vs 8-cihaz tam eğitim paritesi (aynı StreamByteSource + aynı batch_size=8)
        r_1d = train(
            TrainConfig(**common_kw, batch_size=8, jax_devices=1, steps=2, log_every=2, gen_bytes=0, ckpt=os.path.join(td, "m1.npz")),
            train_source=StreamByteSource(lambda: iter(docs), eos_bytes=b"\x00"),
            val_source=StreamByteSource(lambda: iter(docs), eos_bytes=b"\x00"),
        )
        r_8d = train(
            TrainConfig(**common_kw, batch_size=8, jax_devices=0, steps=2, log_every=2, gen_bytes=0, ckpt=os.path.join(td, "m8.npz")),
            train_source=StreamByteSource(lambda: iter(docs), eos_bytes=b"\x00"),
            val_source=StreamByteSource(lambda: iter(docs), eos_bytes=b"\x00"),
        )
        assert r_1d["dp_devices"] == 1 and r_8d["dp_devices"] == 8
        vl_diff = abs(r_1d["val_loss"] - r_8d["val_loss"])
        ck1 = load_jax_checkpoint(r_1d["ckpt"])
        ck8 = load_jax_checkpoint(r_8d["ckpt"])
        ckpt_w_diff = _tree_max_abs_diff(ck1["params"], ck8["params"])
        print(f"  E2E 1-dev vs 8-dev parite: val_loss_diff={vl_diff:.2e} | ckpt_w_diff={ckpt_w_diff:.2e}")
        assert vl_diff < 2e-2 and ckpt_w_diff < 2e-2

        # 2b) 8-cihaz checkpoint + momentum resume + MoE JSONL log + generation
        ck_dir = os.path.join(td, "dp_run")
        r_p1 = train(
            TrainConfig(
                **common_kw,
                batch_size=8,
                steps=4,
                save_dir=ck_dir,
                save_every=2,
                keep_last=2,
                log_every=2,
                gen_bytes=16,
            ),
            train_source=StreamByteSource(lambda: iter(docs), eos_bytes=b"\x00"),
            val_source=StreamByteSource(lambda: iter(docs), eos_bytes=b"\x00"),
        )
        assert r_p1["dp_devices"] == 8 and np.isfinite(r_p1["val_loss"])
        assert os.path.isfile(os.path.join(ck_dir, "step_0000002.npz"))
        assert os.path.isfile(os.path.join(ck_dir, "latest.npz"))

        r_p2 = train(
            TrainConfig(
                **common_kw,
                batch_size=8,
                steps=8,
                save_dir=ck_dir,
                save_every=2,
                keep_last=2,
                log_every=2,
                resume="auto",
                gen_bytes=16,
            ),
            train_source=StreamByteSource(lambda: iter(docs), eos_bytes=b"\x00"),
            val_source=StreamByteSource(lambda: iter(docs), eos_bytes=b"\x00"),
        )
        assert r_p2["dp_devices"] == 8 and np.isfinite(r_p2["val_loss"])
        loaded = load_jax_checkpoint(os.path.join(ck_dir, "latest.npz"))
        assert loaded["train_state"]["step"] == 8 and loaded["opt_state"] is not None
        with open(os.path.join(ck_dir, "metrics.jsonl"), "r", encoding="utf-8") as mf:
            recs = [json.loads(line) for line in mf if line.strip()]
        assert [r["step"] for r in recs] == [1, 2, 4, 5, 6, 8]
        assert len(recs[-1]["moe"]) == 2
        print(f"  8-cihaz E2E Checkpoint/Resume/MoE JSONL: OK! steps={[r['step'] for r in recs]}")

        # 2c) 8-cihaz fold=True (3->2 katlama + jit_logits + donate_argnums)
        fold_kw = dict(common_kw, num_core_layers=1, fold=True)
        r_fold = train(
            TrainConfig(**fold_kw, batch_size=8, steps=4, log_every=2, gen_bytes=0, ckpt=os.path.join(td, "fold8.npz")),
            train_source=StreamByteSource(lambda: iter(docs), eos_bytes=b"\x00"),
            val_source=StreamByteSource(lambda: iter(docs), eos_bytes=b"\x00"),
        )
        assert r_fold["dp_devices"] == 8 and np.isfinite(r_fold["val_loss"])
        assert load_jax_checkpoint(r_fold["ckpt"])["folded"] is True
        print("  8-cihaz fold=True (3->2 katlama + jit_logits): OK!\n")


def test_dp_device_selection_and_guardrails():
    print("=== 3. TEST: --jax-devices Seçimi & Bölünebilirlik Korumaları ===")
    docs = [f"Tiny line #{i} for testing DP selection.\n" for i in range(200)]
    base = dict(backend="jax", model="v2", seq_len=64, d_local=64, d_global=64, n_heads=4, d_expert=128, num_experts=4, steps=1, log_every=1, eval_iters=1, gen_bytes=0)

    with tempfile.TemporaryDirectory() as td:
        r4 = train(
            TrainConfig(**base, batch_size=4, jax_devices=0, ckpt=os.path.join(td, "d4.npz")),
            train_source=StreamByteSource(lambda: iter(docs)),
            val_source=StreamByteSource(lambda: iter(docs)),
        )
        r1 = train(
            TrainConfig(**base, batch_size=3, jax_devices=0, ckpt=os.path.join(td, "d1.npz")),
            train_source=StreamByteSource(lambda: iter(docs)),
            val_source=StreamByteSource(lambda: iter(docs)),
        )
        assert r4["dp_devices"] == 4 and r1["dp_devices"] == 1

        for bad_b, bad_n in [(6, 8), (8, 99)]:
            raised = False
            try:
                train(
                    TrainConfig(**base, batch_size=bad_b, jax_devices=bad_n, ckpt=os.path.join(td, "bad.npz")),
                    train_source=StreamByteSource(lambda: iter(docs)),
                    val_source=StreamByteSource(lambda: iter(docs)),
                )
            except ValueError:
                raised = True
            assert raised, f"Hatalı (batch_size={bad_b}, jax_devices={bad_n}) ValueError fırlatmalıydı!"
    print("  Cihaz seçimi (gcd=4, gcd=1) & ValueError korumaları: OK!\n")


def test_fsdp_step_parity_and_e2e():
    print("=== 4. TEST: 8-Cihaz Blok-Bazlı FSDP/ZeRO-3 + Sharded Muon Parite & E2E ===")
    import inspect

    devs = jax.devices()
    assert len(devs) == 8
    d0 = devs[0]
    mesh = Mesh(np.array(devs), ("dp",))
    rep = NamedSharding(mesh, P())
    dp_sh_1 = NamedSharding(mesh, P("dp", None))
    dp_sh_ga = NamedSharding(mesh, P(None, "dp", None))

    _shard_map = getattr(jax, "shard_map", None)
    if _shard_map is None:
        from jax.experimental.shard_map import shard_map as _shard_map
    _smap_params = inspect.signature(_shard_map).parameters
    _smap_kw = (
        {"check_vma": False}
        if "check_vma" in _smap_params
        else ({"check_rep": False} if "check_rep" in _smap_params else {})
    )

    cfg = JaxV2Config(
        seq_len=64,
        d_local=64,
        d_global=64,
        n_heads=8,
        d_expert=128,
        num_experts=8,
        num_core_layers=2,
        chunk_mtp_weight=0.20,
        grad_checkpoint=True,
    )
    rng = np.random.default_rng(29)

    def _leaf_spec(a):
        return P("dp", *([None] * (a.ndim - 1))) if (a.ndim >= 2 and a.shape[0] % 8 == 0) else P()

    for ga in (1, 2):
        shape = (8, 64) if ga == 1 else (ga, 8, 64)
        xb_np = rng.integers(0, 256, size=shape, dtype=np.int32)
        yb_np = rng.integers(0, 256, size=shape, dtype=np.int32)

        (p0, s0), _ = init_jax_model("v2", cfg, jax.random.PRNGKey(0), dtype=jnp.bfloat16)
        o0 = init_muon_hybrid_state(p0)
        f_mask = make_fsdp_sharding_mask(p0, 8)
        p_specs = jax.tree_util.tree_map(_leaf_spec, p0)
        o_specs = jax.tree_util.tree_map(_leaf_spec, o0)
        p_sh_tree = jax.tree_util.tree_map(lambda sp: NamedSharding(mesh, sp), p_specs)
        o_sh_tree = jax.tree_util.tree_map(lambda sp: NamedSharding(mesh, sp), o_specs)

        def _local_grads(pr, st, x_in, y_in, fsdp_axis=None, cur_mask=None):
            def _micro(p_cur, xm, ym):
                _, tot, ml, aux = apply_jax_model(
                    "v2", p_cur, st, cfg, xm, targets=ym, alpha=0.0,
                    use_mtp=True, return_loop_probs=True, return_logits=False,
                    fsdp_axis=fsdp_axis, fsdp_mask=cur_mask,
                )
                return tot, (ml, aux)

            if ga == 1:
                (_, (ml, aux)), g = jax.value_and_grad(_micro, has_aux=True)(pr, x_in, y_in)
                return g, ml, aux
            init_g = jax.tree_util.tree_map(jnp.zeros_like, pr)
            init_ml = jnp.asarray(0.0, dtype=jnp.float32)
            init_ld = jnp.zeros((cfg.num_experts,), dtype=jnp.float32)
            init_ald = jnp.zeros((cfg.num_core_layers, cfg.num_experts), dtype=jnp.float32)

            def _body(carry, xy):
                ga_g, ga_ml, ga_ld, ga_ald = carry
                xm, ym = xy
                (_, (ml_m, aux_m)), gm = jax.value_and_grad(_micro, has_aux=True)(pr, xm, ym)
                return (
                    jax.tree_util.tree_map(lambda a, b: a + b, ga_g, gm),
                    ga_ml + ml_m,
                    ga_ld + aux_m["avg_expert_load"],
                    ga_ald + aux_m["all_expert_loads"],
                ), aux_m

            (g_s, ml_s, ld_s, ald_s), aux_all = jax.lax.scan(_body, (init_g, init_ml, init_ld, init_ald), (x_in, y_in))
            inv = jnp.asarray(1.0 / float(ga), dtype=jnp.float32)
            aux = jax.tree_util.tree_map(lambda a: a[-1], aux_all)
            aux["avg_expert_load"] = ld_s * inv
            aux["all_expert_loads"] = ald_s * inv
            return jax.tree_util.tree_map(lambda g: (g.astype(jnp.float32) * inv).astype(g.dtype), g_s), ml_s * inv, aux

        @jax.jit
        def _step_1d(p, s, o, xb, yb, k):
            g, ml, aux = _local_grads(p, s, xb, yb)
            np_, no_ = muon_hybrid_step(p, g, o, jnp.asarray(1.0, dtype=jnp.float32), k)
            ns_ = update_moe_biases_jax("v2", s, aux["avg_expert_load"], cfg, bias_lr=5e-3, all_loads=aux["all_expert_loads"])
            return np_, ns_, no_, ml, aux, g

        in_xy = dp_sh_1 if ga == 1 else dp_sh_ga
        in_spec = P("dp", None) if ga == 1 else P(None, "dp", None)

        @jax.jit(donate_argnums=(0, 1, 2))
        def _step_fsdp(p, s, o, xb, yb, k):
            def _fsdp(pl, sl, ol, xbl, ybl, kl):
                g_l, ml_l, aux_l = _local_grads(pl, sl, xbl, ybl, fsdp_axis="dp", cur_mask=f_mask)
                inv_dp = jnp.asarray(1.0 / 8.0, dtype=jnp.float32)
                g_m = jax.tree_util.tree_map(
                    lambda g, sh: (g.astype(jnp.float32) * inv_dp).astype(g.dtype) if sh else jax.lax.pmean(g, "dp"),
                    g_l,
                    f_mask,
                )
                ml_m = jax.lax.pmean(ml_l, "dp")
                aux_m = jax.tree_util.tree_map(lambda a: jax.lax.pmean(a, "dp"), aux_l)
                np_, no_ = muon_hybrid_step(
                    pl, g_m, ol, jnp.asarray(1.0, dtype=jnp.float32), kl,
                    fsdp_axis="dp", fsdp_mask=f_mask, dp_n=8,
                )
                ns_ = update_moe_biases_jax("v2", sl, aux_m["avg_expert_load"], cfg, bias_lr=5e-3, all_loads=aux_m["all_expert_loads"])
                return np_, ns_, no_, ml_m, aux_m, g_m

            return _shard_map(
                _fsdp,
                mesh=mesh,
                in_specs=(p_specs, P(), o_specs, in_spec, in_spec, P()),
                out_specs=(p_specs, P(), o_specs, P(), P(), p_specs),
                **_smap_kw,
            )(p, s, o, xb, yb, k)

        p1, s1, o1, ml1, aux1, g1 = _step_1d(*jax.device_put((p0, s0, o0, xb_np, yb_np, jax.random.PRNGKey(9)), d0))
        p_c, s_c, o_c = jax.tree_util.tree_map(lambda a: jnp.array(a, copy=True), (p0, s0, o0))
        p_fsdp = jax.tree_util.tree_map(jax.device_put, p_c, p_sh_tree)
        o_fsdp = jax.tree_util.tree_map(jax.device_put, o_c, o_sh_tree)
        s_fsdp, k_fsdp = jax.device_put((s_c, jax.random.PRNGKey(9)), rep)
        xb_dp, yb_dp = jax.device_put((xb_np, yb_np), in_xy)

        # Fiziksel sharding kontrolü: W1 (8, 64, 128) -> shard0 (1, 64, 128)
        assert p_fsdp["stage"]["inner"]["core"]["moe"]["W1"].addressable_shards[0].data.shape == (1, 64, 128)

        p8, s8, o8, ml8, aux8, g8 = _step_fsdp(p_fsdp, s_fsdp, o_fsdp, xb_dp, yb_dp, k_fsdp)
        assert p8["stage"]["inner"]["core"]["moe"]["W1"].addressable_shards[0].data.shape == (1, 64, 128)

        ml_diff = abs(float(jax.device_get(ml1)) - float(jax.device_get(ml8)))
        lm_grad_diff = _tree_max_abs_diff(g1["lm_head"]["weight"], g8["lm_head"]["weight"])
        max_grad_diff = _tree_max_abs_diff(g1, g8)
        g1_norm = np.sqrt(sum(float(np.sum(np.asarray(jax.device_get(a), dtype=np.float32) ** 2)) for a in jax.tree_util.tree_leaves(g1)))
        g8_norm = np.sqrt(sum(float(np.sum(np.asarray(jax.device_get(a), dtype=np.float32) ** 2)) for a in jax.tree_util.tree_leaves(g8)))
        grad_norm_ratio = g8_norm / max(g1_norm, 1e-12)
        w_diff = _tree_max_abs_diff(p1, p8)
        load_diff = _tree_max_abs_diff(aux1["all_expert_loads"], aux8["all_expert_loads"])
        _assert_zero_cross_chip_drift(s8, f"fsdp_state(ga={ga})")
        print(
            f"  FSDP ga={ga} (grad_ckpt=True, 8E) | ml_diff={ml_diff:.2e} | lm_grad={lm_grad_diff:.2e} | "
            f"max_grad={max_grad_diff:.2e} | g_ratio={grad_norm_ratio:.4f} | w_diff={w_diff:.2e} | load_diff={load_diff:.2e}"
        )
        assert (
            0.99 < grad_norm_ratio < 1.01
            and ml_diff < 1e-4
            and lm_grad_diff < 1e-3
            and max_grad_diff < 1e-2
            and w_diff < 2e-2
            and load_diff < 1.5e-2
        )

    # 4b) E2E 8-cihaz FSDP train() + checkpoint/resume + fold=True + generate_jax
    docs = [f"Once upon a time #{i}, a curious bird sang in the tall oak tree.\n" for i in range(600)]
    fsdp_kw = dict(
        backend="jax",
        model="v2",
        seq_len=64,
        d_local=64,
        d_global=64,
        n_heads=8,
        d_expert=128,
        num_experts=8,
        num_core_layers=2,
        grad_checkpoint=True,
        jax_sharding="fsdp",
        batch_size=8,
        eval_iters=1,
        seed=42,
        fp8="auto",
    )
    with tempfile.TemporaryDirectory() as td:
        ck_dir = os.path.join(td, "fsdp_run")
        r1 = train(
            TrainConfig(**fsdp_kw, steps=4, save_dir=ck_dir, save_every=2, keep_last=2, log_every=2, gen_bytes=16),
            train_source=StreamByteSource(lambda: iter(docs), eos_bytes=b"\x00"),
            val_source=StreamByteSource(lambda: iter(docs), eos_bytes=b"\x00"),
        )
        assert r1["dp_devices"] == 8 and r1["sharding"] == "fsdp" and np.isfinite(r1["val_loss"])
        loaded1 = load_jax_checkpoint(os.path.join(ck_dir, "latest.npz"))
        assert loaded1["params"]["stage"]["inner"]["core"]["moe"]["W1"].shape == (8, 64, 128)

        r2 = train(
            TrainConfig(**fsdp_kw, steps=8, save_dir=ck_dir, save_every=2, keep_last=2, log_every=2, resume="auto", gen_bytes=16),
            train_source=StreamByteSource(lambda: iter(docs), eos_bytes=b"\x00"),
            val_source=StreamByteSource(lambda: iter(docs), eos_bytes=b"\x00"),
        )
        assert r2["dp_devices"] == 8 and r2["sharding"] == "fsdp" and np.isfinite(r2["val_loss"])
        with open(os.path.join(ck_dir, "metrics.jsonl"), "r", encoding="utf-8") as mf:
            recs = [json.loads(line) for line in mf if line.strip()]
        assert [r["step"] for r in recs] == [1, 2, 4, 5, 6, 8]

        # 4c) FSDP + fold=True (3->2 katlama + re-sharding)
        fold_fsdp_kw = dict(fsdp_kw, num_core_layers=1, grad_checkpoint=False, fold=True)
        r_f = train(
            TrainConfig(**fold_fsdp_kw, steps=4, log_every=2, gen_bytes=0, ckpt=os.path.join(td, "fsdp_fold.npz")),
            train_source=StreamByteSource(lambda: iter(docs), eos_bytes=b"\x00"),
            val_source=StreamByteSource(lambda: iter(docs), eos_bytes=b"\x00"),
        )
        assert r_f["dp_devices"] == 8 and r_f["sharding"] == "fsdp" and np.isfinite(r_f["val_loss"])
        assert load_jax_checkpoint(r_f["ckpt"])["folded"] is True
    print("  8-cihaz FSDP E2E Checkpoint/Resume + fold=True + generate_jax: OK!")
    print("\nTÜM 8-CİHAZ JAX DATA PARALLEL VE FSDP/ZeRO-3 TESTLERİ BAŞARIYLA GEÇTİ!")


if __name__ == "__main__":
    test_dp_step_parity()
    test_dp_e2e_train_ckpt_resume_and_fold()
    test_dp_device_selection_and_guardrails()
    test_fsdp_step_parity_and_e2e()
