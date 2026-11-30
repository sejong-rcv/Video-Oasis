import numpy as np
import torch
from accelerate import Accelerator
from loguru import logger as eval_logger
from torchvision.transforms import InterpolationMode, functional
from tqdm import tqdm
from transformers import AutoTokenizer, Qwen2VLImageProcessor, Qwen2VLVideoProcessor, Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor

from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.models.model_utils.error_sentinels import GENERATION_ERROR, VIDEO_DECODE_ERROR
from lmms_eval.models.model_utils.load_video import load_video_clip
from lmms_eval.models.model_utils.qwen.vision_process import smart_resize


QUESTION_TEMPLATE = (
    "{Question}\n"
    "Please think about this question as if you were a human pondering deeply. "
    "Engage in an internal dialogue using expressions such as 'let me think', 'wait', 'Hmm', 'oh, I see', 'let's break it down', etc, or other natural language thought expressions "
    "It's encouraged to include self-reflection or verification in the reasoning process. "
    "Provide your detailed reasoning between the <think> and </think> tags, and then give your final answer between the <answer> and </answer> tags."
)
ANSWER_TEMPLATE = " Please provide only the single option letter (e.g., A, B, C, D, etc.) within the <answer> </answer> tags."


@register_model("video_r1")
class VideoR1(lmms):
    def __init__(
        self,
        pretrained="Video-R1/Video-R1-7B",
        device="cuda",
        batch_size=1,
        max_frames=128,
        fps=1.0,
        video_min_pixels=100352,
        video_max_pixels=200704,
        use_flash_attention_2=True,
        **kwargs,
    ):
        super().__init__()
        assert not kwargs, f"Unexpected kwargs: {kwargs}"
        assert int(batch_size) == 1, "Video-R1 supports batch_size=1"
        self.pretrained = pretrained
        self.accelerator = Accelerator()
        self._device = torch.device(f"cuda:{self.accelerator.local_process_index}" if self.accelerator.num_processes > 1 else device)
        self._rank = self.accelerator.process_index
        self._world_size = self.accelerator.num_processes
        self.max_frames = int(max_frames)
        self.fps = float(fps)
        self.video_min_pixels = int(video_min_pixels)
        self.video_max_pixels = int(video_max_pixels)
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            pretrained, dtype=torch.bfloat16, device_map=str(self.device),
            attn_implementation="flash_attention_2" if use_flash_attention_2 else "sdpa",
        ).eval()
        # The original checkpoint names a non-existent Qwen2_5_VLImageProcessor.
        processor_config, _ = Qwen2_5_VLProcessor.get_processor_dict(pretrained)
        self.processor = Qwen2_5_VLProcessor(
            image_processor=Qwen2VLImageProcessor.from_pretrained(pretrained),
            video_processor=Qwen2VLVideoProcessor.from_pretrained(pretrained),
            tokenizer=AutoTokenizer.from_pretrained(pretrained),
            chat_template=processor_config.get("chat_template"),
        )
        self.processor.tokenizer.padding_side = "left"

    @property
    def model(self):
        return self._model

    @property
    def config(self):
        return self.model.config

    @property
    def tokenizer(self):
        return self.processor.tokenizer

    @property
    def device(self):
        return self._device

    @property
    def batch_size(self):
        return 1

    def loglikelihood(self, requests):
        raise NotImplementedError("Loglikelihood is not implemented for Video-R1")

    @torch.inference_mode()
    def generate_until(self, requests):
        res = []
        for request in tqdm(requests, disable=self.rank != 0, desc="Model Responding"):
            context, gen_kwargs, doc_to_visual, doc_id, task, split = request.args
            failure = VIDEO_DECODE_ERROR
            try:
                visuals = doc_to_visual(self.task_dict[task][split][doc_id])
                frames, sample_fps = load_video_clip(visuals[0], self.max_frames, self.fps)
                failure = GENERATION_ERROR
                messages = [{"role": "user", "content": [
                    {"type": "video"},
                    {"type": "text", "text": QUESTION_TEMPLATE.format(Question=context) + ANSWER_TEMPLATE},
                ]}]
                prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                video = torch.from_numpy(np.stack([np.asarray(frame) for frame in frames])).permute(0, 3, 1, 2)
                height, width = smart_resize(video.shape[2], video.shape[3], 28, min_pixels=self.video_min_pixels, max_pixels=self.video_max_pixels)
                video = functional.resize(video, [height, width], InterpolationMode.BICUBIC, antialias=True).float()
                inputs = self.processor(
                    text=[prompt], videos=[video], fps=sample_fps,
                    do_sample_frames=False, do_resize=False, return_tensors="pt",
                ).to(self.device)
                generate_kwargs = dict(max_new_tokens=1024, do_sample=True, temperature=0.1, top_p=0.001, top_k=0, use_cache=True)
                generate_kwargs.update(gen_kwargs)
                until = generate_kwargs.pop("until", []) or []
                if not generate_kwargs["do_sample"]:
                    for key in ("temperature", "top_p", "top_k"):
                        generate_kwargs.pop(key, None)
                output_ids = self.model.generate(**inputs, **generate_kwargs)
                answer = self.tokenizer.decode(output_ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
                # The harness's default paragraph delimiter must not cut off reasoning.
                for stop in [until] if isinstance(until, str) else until:
                    if stop and stop != "\n\n":
                        answer = answer.split(stop)[0]
                if not answer.strip():
                    raise ValueError("Model returned an empty response")
            except Exception as exc:
                eval_logger.error(f"{task}/{doc_id}: {failure}: {exc}")
                answer = failure
            res.append(answer)
            self.cache_hook.add_partial("generate_until", (context, gen_kwargs), answer)
        return res

    def generate_until_multi_round(self, requests):
        raise NotImplementedError("Multi-round generation is not implemented for Video-R1")
