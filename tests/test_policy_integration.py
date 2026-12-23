"""CPU forward/backward through the repository wrappers with small substitute backbones."""
from __future__ import annotations

import ast
import copy
import importlib.util
import inspect
from pathlib import Path
from types import SimpleNamespace

import unittest

ROOT = Path(__file__).resolve().parents[1]
IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = -200


def get_pg_manager():
    return None


def extract(path, name, cls=None):
    # Import only the relevant bodies, without the project's CUDA-only imports.
    path = ROOT / path
    module = ast.parse(path.read_text())
    if cls:
        module = next(n for n in module.body if getattr(n, "name", None) == cls)
    node = next(n for n in module.body if getattr(n, "name", None) == name)
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), globals(), namespace)
    return namespace[name]


HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    import torch.nn as nn
    import torch.distributed as dist
    from mobilevla.grpo import (
        PROTOCOL_VERSION, attach_policy, backward_group, completion_logps,
        grpo_loss, policy_update, load_policy_update, score_group,
    )

    calculate_loss_weight = extract("llava/train/utils.py", "calculate_loss_weight")

    class TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(8, 4)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(4, 4)
            self.lm_head = nn.Linear(4, 8)
            self.config = SimpleNamespace()

        def forward(self, inputs_embeds, labels=None, **kwargs):
            logits = self.lm_head(self.self_attn.q_proj(inputs_embeds.cumsum(1)))
            return SimpleNamespace(logits=logits, loss=None)

    class TinyVLM(nn.Module):
        device = "cpu"
        forward = extract("llava/model/language_model/llava_llama.py", "forward", "LlavaLlamaModel")
        prepare_inputs_labels_for_multimodal = extract(
            "llava/model/llava_arch.py", "prepare_inputs_labels_for_multimodal", "LlavaMetaForCausalLM"
        )
        for method in ("get_vision_tower", "get_mm_projector", "freezed_module_patch", "encode_images",
                       "_encode_multi_modal", "_project_rgb"):
            locals()[method] = extract("llava/model/llava_arch.py", method, "LlavaMetaModel")

        def __init__(self):
            super().__init__()
            self.llm = TinyLM()
            self.config = SimpleNamespace(model_dtype="torch.float32", use_pretrained_geometry=True,
                                          to_dict=lambda: {"model_type": "llama"})
            self.mm_projector = nn.Sequential(nn.Linear(3, 4))
            self.vision_tower = nn.Identity()
            self.depth_tower = nn.Linear(1, 2)
            self.point_tower = nn.Identity()
            self.depth_bridge = nn.Linear(2, 4)
            self.point_bridge = nn.Linear(3, 4)


@unittest.skipUnless(HAS_TORCH, "requires PyTorch")
class PolicyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.model = TinyVLM().eval()
        self.batch = dict(
            protocol=PROTOCOL_VERSION, run_id="test", policy_version=0,
            prompt_ids=torch.tensor([[1, -200, -200, -200, 3]]),
            images={"token_types": ["rgb", "depth", "point"], "rgb": torch.full((1, 4, 3), 0.01),
                    "depth": torch.ones(1, 2, 1), "point": torch.ones(1, 3, 3)},
            completion_ids=torch.tensor([[4, 0], [6, 0]]),
            completion_mask=torch.tensor([[True, True], [True, False]]),
            advantages=torch.tensor([1., -1.]),
        )

    def test_reject_truncated_action(self):
        self.model.llm.config.tokenizer_model_max_length = 7
        with self.assertRaisesRegex(ValueError, "Multimodal input exceeds"):
            completion_logps(self.model, self.batch)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "requires Transformers")
    def test_geometry_config_roundtrip(self):
        import runpy
        from tempfile import TemporaryDirectory

        config_type = runpy.run_path(str(ROOT / "llava/model/configuration_llava.py"))["LlavaConfig"]
        encoders = dict(depth_tower_cfg="depth_anything_v2", point_tower_cfg="point_transformer_v3")
        self.assertFalse(config_type().use_pretrained_geometry)
        self.assertFalse(config_type(depth_tower_cfg="depth_anything_v2",
                                     point_tower_cfg="point_transformer").use_pretrained_geometry)
        self.assertTrue(config_type(**encoders).use_pretrained_geometry)
        for enabled in (True, False):
            with self.subTest(enabled=enabled), TemporaryDirectory() as tmp:
                config_type(use_pretrained_geometry=enabled, **encoders).save_pretrained(tmp)
                self.assertIs(config_type.from_pretrained(tmp).use_pretrained_geometry, enabled)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "requires Transformers")
    def test_saved_context_overrides_base_model(self):
        import runpy
        import sys
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from transformers import BertTokenizer, LlamaConfig, LlamaForCausalLM, PretrainedConfig

        with patch.dict(sys.modules, {"llava.utils.logging": SimpleNamespace(logger=None)}):
            builder = runpy.run_path(str(ROOT / "llava/model/language_model/builder.py"))
        with TemporaryDirectory() as tmp:
            base = Path(tmp) / "llm"
            LlamaForCausalLM(LlamaConfig(vocab_size=8, hidden_size=16, intermediate_size=32,
                                         num_hidden_layers=1, num_attention_heads=2,
                                         max_position_embeddings=64)).save_pretrained(base)
            vocab = base / "vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n")
            BertTokenizer(str(vocab), model_max_length=64).save_pretrained(str(base))
            PretrainedConfig(use_pretrained_geometry=True, mobilevla_context=128,
                             model_dtype="torch.float32").save_pretrained(tmp)
            model, tokenizer = builder["build_llm_and_tokenizer"](str(base), PretrainedConfig.from_pretrained(tmp))
            self.assertEqual(model.config.tokenizer_model_max_length, 128)
            self.assertEqual(tokenizer.model_max_length, 128)
            self.assertEqual(model.config.rope_scaling["factor"], 2.0)

    def test_forward_without_labels_or_process_group(self):
        logps = completion_logps(self.model, self.batch)
        self.assertEqual(logps.shape, (2, 2))
        self.assertEqual(logps[1, 1].item(), 0)
        self.assertLess(logps[0, 1].item(), 0)
        self.assertTrue(torch.allclose(logps, score_group(self.model, self.batch), atol=1e-5))
        self.assertTrue(logps.requires_grad)

    def test_clip_on_sequence_and_padding_invariance(self):
        batch = self.batch
        batch.update(old_logps=torch.tensor([[-2.1, -2.1], [-2., -8000.]]),
                     ref_logps=torch.tensor([[-2., -2.], [-2., 8000.]]))
        self.assertAlmostEqual(grpo_loss(torch.full((2, 2), -2.), batch).item(), -0.1, places=6)
        batch["advantages"].zero_()
        self.assertGreater(grpo_loss(torch.full((2, 2), -2.1), batch).item(), 0)

    @unittest.skipUnless(importlib.util.find_spec("peft"), "requires PEFT")
    def test_single_update_and_frozen_reference(self):
        batch, model = self.batch, self.model
        reference = score_group(model, batch)
        policy = attach_policy(model)
        self.assertFalse(model.depth_tower.weight.requires_grad)
        self.assertFalse(model.llm.lm_head.weight.requires_grad)
        batch.update(old_logps=score_group(model, batch), ref_logps=reference)
        self.assertTrue(torch.equal(batch["old_logps"], reference))
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.01)
        initial = policy_update(model)
        backward_group(model, batch, 1, 0.04, 0.2)
        for name in ("mm_projector", "point_bridge", "depth_bridge", "llm.self_attn.q_proj"):
            self.assertTrue(any(n.startswith(name) and p.grad is not None and p.grad.abs().sum() > 0
                                for n, p in model.named_parameters()), name)
        optimizer.step()
        current = score_group(model, batch)
        self.assertFalse(torch.allclose(current, reference))
        with policy.disable_adapter():
            self.assertTrue(torch.equal(score_group(model, batch), reference))
        self.assertTrue(torch.equal(score_group(model, batch), current))
        updated = policy_update(model)
        load_policy_update(model, initial)
        self.assertTrue(torch.equal(score_group(model, batch), reference))
        load_policy_update(model, updated)
        merged = policy.merge_and_unload(safe_merge=True)
        self.assertTrue(torch.allclose(score_group(merged, batch), current, atol=1e-4))

    @unittest.skipUnless(importlib.util.find_spec("peft"), "requires PEFT")
    def test_peft_checkpoint_with_real_tiny_llama(self):
        import tempfile
        from transformers import LlamaConfig, LlamaForCausalLM
        from peft import PeftModel
        from mobilevla.checkpoints import load_non_lora, save_base_parameter

        model = self.model
        model.llm = LlamaForCausalLM(LlamaConfig(vocab_size=8, hidden_size=4, intermediate_size=16,
                                                num_hidden_layers=1, num_attention_heads=1,
                                                max_position_embeddings=256))
        base = copy.deepcopy(model)
        policy = attach_policy(model)
        for name, p in model.named_parameters():
            if "lora_B" in name:
                torch.nn.init.uniform_(p, -.1, .1)
        expected = score_group(model, self.batch)
        with tempfile.TemporaryDirectory() as root:
            frozen = {n: p.detach() for n, p in policy.named_parameters()
                      if "lora_" not in n and save_base_parameter(n, p)}
            path = Path(root) / "non_lora_trainables.bin"
            torch.save(frozen, path)
            policy.save_pretrained(root, save_embedding_layers=False)
            base.depth_bridge.reset_parameters()
            base.mm_projector[0].reset_parameters()
            load_non_lora(base, path)
            restored = PeftModel.from_pretrained(base, root).merge_and_unload().eval()
            self.assertTrue(torch.allclose(score_group(restored, self.batch), expected, atol=1e-5))

    def test_geometry_wrappers(self):
        import sys
        from unittest.mock import patch
        from mobilevla.geometry import DepthAnythingTokens, PointTransformerV3Tokens

        class MockDino(nn.Module):
            embed_dim = 4
            def __init__(self):
                super().__init__()
                self.channels = nn.Linear(3, self.embed_dim)

            def get_intermediate_layers(self, image, layers):
                self.last_shape = image.shape
                return [self.channels(image[:, :, ::14, ::14].flatten(2).transpose(1, 2))]

        class MockPoint(nn.Module):
            def __init__(self, **kwargs):
                super().__init__()
                self.options = kwargs
                self.linear = nn.Linear(kwargs["in_channels"], 8)

            def forward(self, data):
                return SimpleNamespace(feat=self.linear(data["feat"]))

        cfg = SimpleNamespace(depth_variant="vits", ptv3_options={"enc_channels": [8]}, auxiliary_weights_file="aux")
        depth = SimpleNamespace(pretrained=MockDino(), intermediate_layer_idx={"vits": [1, 4, 8, 11]})
        with patch("mobilevla.geometry.depth_model", return_value=depth):
            tower = DepthAnythingTokens(cfg)
            self.assertEqual(tower(torch.rand(2, 1, 18, 16)).shape, (2, 49, 4))
            self.assertEqual(tower.encoder.last_shape, (2, 3, 392, 392))
        mod = "pointcept.models.point_transformer_v3.point_transformer_v3m1_base"
        with patch.dict(sys.modules, {mod: SimpleNamespace(PointTransformerV3=MockPoint)}):
            points = PointTransformerV3Tokens(cfg).bfloat16()
            self.assertEqual(points.encoder.linear.weight.dtype, torch.float32)
            self.assertTrue(points.encoder.options["enc_mode"])
            self.assertFalse(points.encoder.options["shuffle_orders"])
            self.assertEqual(points(torch.randn(2, 128, 3)).shape, (2, 32, 8))

    @unittest.skipUnless(importlib.util.find_spec("requests"), "requires requests")
    def test_sampler_keeps_zero_advantage_group(self):
        from gen_worker import make_group
        from mobilevla.actions import RewardConfig, parse_answer
        self.model.config.num_video_frames = 2
        runner = SimpleNamespace(model=self.model, tokenizer=SimpleNamespace(pad_token_id=0),
                                 prepare_observation=lambda *args: {
                                     "images": self.batch["images"], "input_ids": self.batch["prompt_ids"]},
                                 sample_prepared=lambda *args, **kw: ("<think>x</think><answer>stop</answer>",
                                                                      torch.tensor([4, 0])))
        args = SimpleNamespace(group_size=8, max_new_tokens=4, reward=RewardConfig())
        sample = dict(images=["a"], depth=["b"], question="?", target=parse_answer("stop"), task="navigation")
        group = make_group(runner, sample, args, ("run", 0), "model")
        self.assertEqual(group["completion_ids"].shape, (8, 2))
        self.assertFalse(group["advantages"].any())
        self.assertTrue(group["completion_mask"].all())
