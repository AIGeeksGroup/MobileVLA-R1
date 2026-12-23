#!/bin/bash
set -euo pipefail

OUTPUT="${OUTPUT_DIR:-./checkpoints/navila-8b-8f-sft-lora/sft_new1}"  # Change output dir name to track runs

export WANDB_MODE=offline

torchrun --nnodes=1 --nproc_per_node="${GPUS_PER_NODE:-4}" --master_port=29500 \
    --master_addr 127.0.0.1 --node_rank=0 \
    llava/train/train_mem.py \
    --longvila_sampler True \
    --ddp_find_unused_parameters False \
    --model_name_or_path "${MODEL_PATH:?Set MODEL_PATH to the base full model}" \
    --version llama_3 \
    --seed 10 \
    --data_mixture cot_episode+nav_cot_vln \
    --vision_tower google/siglip-so400m-patch14-384 \
    --mm_vision_select_feature cls_patch \
    --use_pretrained_geometry True \
    --mm_projector linear \
    --num_video_frames 8 \
    \
    --lora_enable True \
    --lora_r 16 \
    --lora_alpha 32 \
    --lora_dropout 0.1 \
    --lora_llm True \
    --lora_vt False \
    --lora_bias none \
    \
    --tune_vision_tower False \
    --tune_mm_projector True \
    --tune_language_model True \
    \
    --use_depth_tower True \
    --use_point_tower True \
    --depth_tower depth_anything_v2 \
    --point_tower point_transformer_v3 \
    --depth_variant "${DEPTH_ANYTHING_VARIANT:-vitl}" \
    --ptv3_config "${PTV3_CONFIG:-}" \
    \
    --navcot_use_depth True \
    --navcot_use_point True \
    --navcot_image_root "${NAVCOT_IMAGE_ROOT:?Set NAVCOT_IMAGE_ROOT}" \
    --navcot_depth_root "${NAVCOT_DEPTH_ROOT:?Set NAVCOT_DEPTH_ROOT}" \
    --navcot_depth_format "${NAVCOT_DEPTH_FORMAT:-png}" \
    --navcot_depth_scale 1000 \
    --navcot_pointcloud_points 2048 \
    --navcot_depth_frames 1 \
    \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio resize \
    --bf16 True \
    --output_dir "$OUTPUT" \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 1 \
    --do_eval False \
    --save_strategy "steps" \
    --save_steps 10000 \
    --fps 0.0 \
    --save_total_limit 1 \
    --learning_rate 2e-4 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length "${MODEL_MAX_LENGTH:-8192}" \
    --gradient_checkpointing True \
    --dataloader_num_workers 16 \
    --lazy_preprocess True \
    --report_to wandb \
    "$@"
