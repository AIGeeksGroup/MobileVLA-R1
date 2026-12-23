# Copyright 2024 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

from transformers import PretrainedConfig


class LlavaConfig(PretrainedConfig):
    model_type = "llava"

    def __init__(
        self,
        llm_cfg=None,
        vision_tower_cfg=None,
        mm_projector_cfg=None,
        architectures=None,
        resume_path=None,
        hidden_size=None,
        mm_hidden_size=None,
        image_aspect_ratio=None,
        num_video_frames=None,
        fps=None,
        mm_vision_select_layer=None,
        mm_vision_select_feature=None,
        mm_use_im_start_end=False,
        mm_use_im_patch_token=True,
        mm_projector_lr=None,
        vision_resolution=None,
        interpolate_mode=None,
        s2=None,
        s2_scales=None,
        s2_max_split_size=None,
        num_time_tokens=None,
        time_token_format=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.architectures = architectures
        self.llm_cfg = llm_cfg
        self.vision_tower_cfg = vision_tower_cfg
        self.mm_projector_cfg = mm_projector_cfg
        self.resume_path = resume_path

        self.hidden_size = hidden_size
        self.mm_hidden_size = mm_hidden_size
        self.image_aspect_ratio = image_aspect_ratio
        self.num_video_frames = num_video_frames
        self.fps = fps
        self.mm_vision_select_layer = mm_vision_select_layer
        self.mm_vision_select_feature = mm_vision_select_feature
        self.mm_use_im_start_end = mm_use_im_start_end
        self.mm_use_im_start_end = mm_use_im_start_end
        self.mm_use_im_patch_token = mm_use_im_patch_token
        self.mm_projector_lr = mm_projector_lr
        self.vision_resolution = vision_resolution
        self.interpolate_mode = interpolate_mode
        self.s2 = s2
        self.s2_scales = s2_scales
        self.s2_max_split_size = s2_max_split_size
        self.num_time_tokens = num_time_tokens
        self.time_token_format = time_token_format
        self.depth_tower_cfg = kwargs.pop("depth_tower_cfg", None)
        self.point_tower_cfg = kwargs.pop("point_tower_cfg", None)
        # Earlier exports identify the geometry stack through the encoder pair.
        self.use_pretrained_geometry = kwargs.get(
            "use_pretrained_geometry",
            self.depth_tower_cfg == "depth_anything_v2" and self.point_tower_cfg == "point_transformer_v3",
        )
        self.use_depth_tower = kwargs.pop("use_depth_tower", False)
        self.use_point_tower = kwargs.pop("use_point_tower", False)
        self.depth_hidden_size = kwargs.pop("depth_hidden_size", None)
        self.point_hidden_size = kwargs.pop("point_hidden_size", None)
        self.pointcloud_points = kwargs.pop("pointcloud_points", None)
