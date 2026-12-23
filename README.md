# <img src="./assets/mobilevlar1_logo.png" alt="logo" width="40"/> MobileVLA-R1: Reinforcing Vision-Language-Action for Mobile Robots

> [!NOTE]
> [**MobileVLA-R1 2.0**](https://aigeeksgroup.github.io/MobileVLA-R1-2.0/) is out! Structured reasoning and GRPO bring more reliable mobile robot control. 🤖


This is the official repository for the paper:
> **MobileVLA-R1: Reinforcing Vision-Language-Action for Mobile Robots**
>
> [Ting Huang](https://github.com/Believeht029)\*, [Dongjian Li]()\*, [Rui Yang]()\*, [Zeyu Zhang](https://steve-zeyu-zhang.github.io/)\*<sup>†</sup>, [Zida Yang](), and [Hao Tang](https://ha0tang.github.io/)<sup>#</sup>
>
> \*Equal contribution. <sup>†</sup>Project lead. <sup>#</sup>Corresponding author.
>
> ***ECCV 2026***
> 
> ### [Paper](https://arxiv.org/abs/2511.17889) | [Website](https://aigeeksgroup.github.io/MobileVLA-R1/) | [Data](https://huggingface.co/datasets/AIGeeksGroup/MobileVLA-CoT) | [Models](https://huggingface.co/AIGeeksGroup/MobileVLA-R1) | [HF Paper](https://huggingface.co/papers/2511.17889)



https://github.com/user-attachments/assets/b167ebe6-cd72-470f-9b54-07e6e0989a4e



## ✏️ Citation
If you find our code or paper helpful, please consider starring ⭐ us and citing:
```bibtex
@article{huang2025mobilevla,
  title={MobileVLA-R1: Reinforcing Vision-Language-Action for Mobile Robots},
  author={Huang, Ting and Li, Dongjian and Yang, Rui and Zhang, Zeyu and Yang, Zida and Tang, Hao},
  journal={arXiv preprint arXiv:2511.17889},
  year={2025}
}
```

---

## 🏃 Intro MobileVLA-R1
MobileVLA-R1 enables robust real-world quadruped control by unifying language reasoning and continuous action through structured CoT alignment and GRPO training.

Grounding natural-language instructions into continuous control for quadruped robots remains a fundamental challenge in vision language action.
Existing methods struggle to bridge high-level semantic reasoning and low-level actuation, leading to unstable grounding and weak generalization in the real-world.
To address these issues, we present MobileVLA-R1, a unified vision–language–action framework that enables explicit reasoning and continuous control for quadruped robots.
We construct MobileVLA-CoT, a large-scale dataset of multi-granularity CoT for embodied trajectories, providing structured reasoning supervision for alignment.
Built upon this foundation, we introduce a two-stage training paradigm that combines supervised CoT alignment with GRPO reinforcement learning to enhance reasoning consistency, control stability, and long-horizon execution.
Extensive evaluations on VLN and VLA tasks demonstrate superior performance over strong baselines, with approximately a 5\% improvement.
Real-world deployment on a quadruped robot validates robust performance in complex environments.

![image](./assets/structure.png)

## 📰 News

<b>2026/09/06:</b> 🚀 We introduce <a href="https://github.com/AIGeeksGroup/MobileVLA-R1-2.0"><b>MobileVLA-R1 2.0</b></a>!

<b>2026/06/18:</b> 🎉 MobileVLA-R1 has been accepted to <b>ECCV 2026</b>!

<b>2025/12/05:</b> 📣 Our paper has been promoted by <a href="https://mp.weixin.qq.com/s/d9y8Rchx7ZHqfIEIwfmy4A"><b>AI Era</b></a>.

<b>2025/11/30:</b> 🔔 Our paper has been promoted by <a href="https://mp.weixin.qq.com/s/xwNx1-yGbCOwUiVjJ3_IKA"><b>Embodied Intelligent Mind</b></a>.

<b>2025/11/27:</b> 🎉 Our paper has been shared by <a href="https://x.com/_akhaliq/status/1993983918551322807"><b>AK</b></a>.

## TODO List

- [x] Upload our paper to arXiv and build project pages.
- [x] Release MobileVLA-CoT dataset.
- [x] Upload the code.

## Training and evaluation

The training scripts enable `--use_pretrained_geometry True`. SigLIP encodes the RGB history, Depth Anything V2 encodes depth maps and Point Transformer V3 encodes point clouds. Each encoder stays frozen while LoRA adapts the language model and the three projections. The same sensor inputs are used for supervised training, policy optimization and inference.

### Environment and weights

Run `bash environment_setup.sh mobilevla` on Linux with CUDA. The project pins PyTorch 2.3, PEFT 0.9 and Transformers 4.37.2 with local patches. The geometry path additionally requires these upstream source packages and their dependencies on the Python import path.

- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) provides `depth_anything_v2.dpt.DepthAnythingV2`. Use a relative-depth checkpoint matching `DEPTH_ANYTHING_VARIANT` (`vits`, `vitb` or `vitl`).
- [Pointcept PT-v3m1](https://github.com/Pointcept/Pointcept/blob/main/pointcept/models/point_transformer_v3/point_transformer_v3m1_base.py) provides the `enc_mode` implementation. Install Pointcept with its CUDA-compatible spconv and torch-scatter dependencies. Use an encoder-only state dictionary. A `state_dict` wrapper, `module.` and `backbone.` prefixes are accepted. Set `PTV3_CONFIG` to a JSON file of matching constructor options if needed. The default uses three XYZ channels. Six- or nine-channel configurations zero-fill unavailable attributes. Incompatible weights fail strict loading.
- Supply a full NaVILA LLaMA3-8B checkpoint containing the tokenizer, LLM, SigLIP vision tower and projector configuration. Initial SFT replaces the inherited RGB MLP with a linear projection. All three linear projection bases are saved with the adapter. Full exports include the geometry weights in `auxiliary_model.bin`.

```bash
export MODEL_PATH=/path/to/navila-full
export PYTHONPATH="/path/to/Depth-Anything-V2:/path/to/Pointcept:${PYTHONPATH:-}"
export DEPTH_ANYTHING_WEIGHTS=/weights/depth_anything_v2_vitl.pth
export DEPTH_ANYTHING_VARIANT=vitl
export PTV3_WEIGHTS=/weights/ptv3-encoder.pth
export NAVCOT_IMAGE_ROOT=/data/rgb
export NAVCOT_DEPTH_ROOT=/data/depth
export NAVCOT_DEPTH_FORMAT=npy
```

### Data preparation

Download [MobileVLA-CoT](https://huggingface.co/datasets/AIGeeksGroup/MobileVLA-CoT). Public Episode and Step files can contain nested `episodes` and `steps` arrays. Pass a file or a directory of `*_CoT_clean.json` files. For the nested release, supply a JSON list or JSONL manifest built from the corresponding **training** trajectories. The following two lines illustrate an episode and a step.

```jsonl
{"task_name":"example","episode_id":"000001","split":"train","images":["example/1/0.jpg","example/1/1.jpg"]}
{"task_name":"example","episode_id":"000001","step_idx":0,"split":"train","images":["example/1/0.jpg"],"velocity":[0.3,0.0,0.0],"action_label":"go forward"}
```

Use the exact task and episode IDs and, for control, the exact time step. The manifest must supply chronological observations available at that step and verified targets. A 12-element `command` is also accepted with a separate discrete label. Only its first three elements enter the velocity target. The converter preserves the rationale and replaces a prose Step answer with the verified command. It rejects duplicate or missing joins and declared non-training splits. Missing split metadata requires independent provenance checks. Already aligned records with `images`, `instruction` and `a` can omit the manifest.

```bash
export COT_EPISODE_DATA=/data/episode.jsonl
export NAV_COT_DATA=/data/nav.jsonl
export COT_STEP_DATA=/data/step-subset.jsonl
python scripts/prepare_cot_annotations.py --input /data/MobileVLA-CoT-Episode-18K --trajectories /data/trajectory-index.jsonl --task episode --output "$COT_EPISODE_DATA"
python scripts/prepare_cot_annotations.py --input /data/Nav_CoT_FINAL_38K.jsonl --task navigation --output "$NAV_COT_DATA"
python scripts/prepare_cot_annotations.py --input /data/MobileVLA-CoT-Step-80K --trajectories /data/trajectory-index.jsonl --task control --limit 10000 --output "$COT_STEP_DATA"
python scripts/prepare_depth.py --input "$COT_EPISODE_DATA" "$NAV_COT_DATA" "$COT_STEP_DATA" --image-root "$NAVCOT_IMAGE_ROOT" --depth-root "$NAVCOT_DEPTH_ROOT"
```

The 10K subset is an example. Choose the subset for the experiment. Depth generation writes float32 NPY under parallel paths. Existing aligned maps can be used directly. For millimeter PNG files use `NAVCOT_DEPTH_FORMAT=png`. Use consistent depth conventions during training and evaluation.

For new synthesis, `scripts/cot_engine.py generate` accepts labeled training records with `task_type`, `instruction`, `images`, optional `depth_images`, `history`, `state` and `outcome`. It requires `GEMINI_API_KEY` and explicit `--send-to-gemini` because observations and targets leave the machine. The default teacher is `gemini-2.5-flash` and can be overridden with `--model`. The generated candidates start unapproved. Review safety and visual consistency before setting `safety_approved` and `manual_approved` on each accepted record. Run `scripts/cot_engine.py verify --input reviewed.jsonl --output filtered.jsonl --limits VX VY YAW` with numeric limits to check format, command agreement, velocity bounds and approvals. Rejected rows are reported on stderr. The verification step runs offline.

### Stage 1 · Supervised alignment

```bash
export RUN_ROOT=./checkpoints/cold-start
GPUS_PER_NODE=4 bash scripts/train/sft_cold_start.sh
```

The wrapper trains Episode + Nav, merges the adapter, then trains the Step subset and exports `$RUN_ROOT/sft-model`. It defaults to four DDP processes, eight RGB frames, frozen perception encoders, LoRA on LLaMA attention and the three projectors (rank 16, alpha 32), AdamW, 2e-4 and cosine scheduling. Set `GPUS_PER_NODE` for other machines. The script uses `MODEL_MAX_LENGTH=8192` by default and saves this limit for inference. Oversize multimodal examples raise an error to prevent truncation of the action target. For one stage use `scripts/train/sft_8frames.sh` and pass the desired `--data_mixture`. Keep sequence parallelism disabled.

### Stage 2 · Offline GRPO

```bash
export MODEL_PATH="$RUN_ROOT/sft-model"
CUDA_VISIBLE_DEVICES=0 python train.py --dataset "$COT_STEP_DATA" --output-dir ./checkpoints/grpo
```

The local path samples eight answers per input and accumulates five complete groups per update for 1,000 updates on one GPU. It uses AdamW at 1e-6, beta 0.04 and clip 0.2. A new LoRA policy shares the frozen SFT model. Disabling the adapter gives the reference policy. Old probabilities are recorded before the update. All three paths reuse input tensors, completion IDs and masks. The loss clips the sequence likelihood ratio, sums conditional KL estimates over valid tokens and averages over answers. Equal-reward groups still contribute KL. `--microbatch` controls answers per backward pass independently of group size.

By default the sampler uses the maximum absolute planar component and the maximum absolute yaw rate on the supplied training targets, with 1 for an all-zero axis. Set `--velocity-scale`, `--yaw-scale`, `--movement-weight`, `--action-weight` and `--format-weight` to override. Weights default to 1. Navigation-only targets compare the Habitat action and repeat count plus format. They do not provide a continuous motion reward.

Intermediate saves are adapters. The final step is a merged full model. To export an intermediate adapter use `python merge.py --base-model "$MODEL_PATH" --lora-path ./checkpoints/grpo/step_50 --output-dir ./checkpoints/export`. Keep the original SFT base for this operation.

The separate trainer, worker and reference service remain available with protocol v3. Restart all three together and use a fresh shared updates directory. Leave `GEN_DATASET` unset for the trainer in this mode. The worker takes the reward and observation options. LoRA updates are published after each optimizer step.

```bash
CUDA_VISIBLE_DEVICES=0 python ref_server.py
CUDA_VISIBLE_DEVICES=1 python train.py --updates ./model_updates
CUDA_VISIBLE_DEVICES=2 python gen_worker.py --dataset "$COT_STEP_DATA" --updates ./model_updates
```

### Evaluation

Run from the repository root. Use an absolute checkpoint path. R2R and English RxR default to the MobileVLA val-unseen configurations and the DA-V2 depth provider, which needs its original weights. To select simulator depth append `MOBILEVLA.DEPTH_SOURCE simulator` and report that change. Set `CONFIG=navila` to use the baseline configuration.

```bash
bash evaluation/scripts/eval/r2r.sh /absolute/checkpoint 1 0 0
bash evaluation/scripts/eval/rxr.sh /absolute/checkpoint 1 0 0
python inference_remote.py --model_path /absolute/checkpoint --host 127.0.0.1
```

The server accepts `depth_maps` (NPY or PNG), optional calibrated `points` (N × 3 NPY), a task and `raw_only` for onboard parsing. Provide the modalities required by the checkpoint.

- **QUARD**. Run `python evaluation/control.py quard --factory my_env:create --url http://127.0.0.1:8000`. The external simulator adapter must expose `reset(task, episode_index)`, `step(velocity, action_label)` and `close()`. Reset returns an observation with RGB, depth and instruction. Step returns the next observation, done and an info dictionary containing the official boolean terminal success. The runner reports six task rates over 25 trials each. Invalid commands and timeouts count as failures.
- **Go2**. The client in `evaluation/control.py go2` defaults to dry run. Its source must provide `observe()` and `close()`. Each synchronized observation supplies RGB, depth, instruction, a local monotonic acquisition timestamp in `monotonic_time` and normalized camera-frame points, or LiDAR XYZ with `lidar_to_camera` extrinsics. Supply site-approved velocity bounds and a freshness limit. Hardware mode requires explicit execution, a network interface, the [Unitree SDK](https://github.com/unitreerobotics/unitree_sdk2_python), a live `motion_enabled()` interlock and an independently enforced `arm_watchdog(seconds)` stop deadline. Only locomotion and stop are handled. Other skills fail closed. Validate with the site safety system before hardware use. The runner targets 5 Hz without guaranteeing a latency bound.

The repository does not include QUARD simulator assets, calibrated Go2 sensor drivers or a hardware watchdog. These adapters must be supplied for the corresponding measurements.

### Regression checks

```bash
python -m unittest discover -s tests -v
```

Install torch, PEFT and Transformers to exercise the CPU forward, backward, frozen reference and checkpoint tests. The tests use small models and substitute geometry backbones. They do not measure 8B GPU training, physical latency or benchmark performance.

## 🌟 Star History

[![Star History Chart](https://api.star-history.com/svg?repos=AIGeeksGroup/MobileVLA-R1&type=date&legend=top-left)](https://www.star-history.com/#AIGeeksGroup/MobileVLA-R1&type=date&legend=top-left)

## 😘 Acknowledgement
We thank the authors of [Qwen](https://github.com/QwenLM/Qwen), [NaVILA](https://github.com/AnjieCheng/NaVILA) and [DeepSeek-Math](https://github.com/deepseek-ai/DeepSeek-Math) for their open-source code.
