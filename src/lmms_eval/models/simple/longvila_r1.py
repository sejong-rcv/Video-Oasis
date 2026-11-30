import importlib

import torch
from accelerate import Accelerator
from loguru import logger as eval_logger
from tqdm import tqdm
from transformers import AutoModel

from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.models.model_utils.error_sentinels import GENERATION_ERROR, VIDEO_DECODE_ERROR
from lmms_eval.models.model_utils.load_video import load_video_clip


THINKING_PROMPT = "You are a helpful assistant. The user asks a question, and then you solves it.\n\nPlease first think deeply about the question based on the given video, and then provide the final answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\n\nQuestion: {question}"


@register_model("longvila_r1")
class LongVILAR1(lmms):
    def __init__(
        self,
        pretrained="Efficient-Large-Model/LongVILA-R1-7B",
        device="cuda",
        batch_size=1,
        max_frames=128,
        fps=1.0,
        thinking=False,
        use_flash_attention_2=True,
        **kwargs,
    ):
        super().__init__()
        assert not kwargs, f"Unexpected kwargs: {kwargs}"
        assert int(batch_size) == 1, "LongViLA-R1 supports batch_size=1"
        self.pretrained = pretrained
        self.accelerator = Accelerator()
        self._device = torch.device(f"cuda:{self.accelerator.local_process_index}" if self.accelerator.num_processes > 1 else device)
        self._rank = self.accelerator.process_index
        self._world_size = self.accelerator.num_processes
        self.max_frames = int(max_frames)
        self.fps = float(fps)
        self.thinking = thinking
        # The remote loader uses .cuda() for the vision tower and projector.
        if self.device.type != "cuda":
            raise ValueError("LongViLA-R1 requires a CUDA device")
        if self.device.index is None:
            self._device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(self.device)
        self._model = AutoModel.from_pretrained(
            pretrained, trust_remote_code=True, torch_dtype=torch.float16, device_map="cuda",
        ).eval()
        attention = "flash_attention_2" if use_flash_attention_2 else "sdpa"
        self.model.llm.set_attn_implementation(attention)
        self.model.vision_tower.vision_tower.set_attn_implementation(attention)
        self.model.config.num_video_frames = self.max_frames
        self.model.config.fps = self.fps
        if type(self.model.encoders["video"]).__name__ == "TSPVideoEncoder" and self.max_frames > 128:
            raise ValueError("TSP padding is supported for max_frames <= 128")
        remote = importlib.import_module(type(self.model).__module__)
        self.process_images = remote.process_images
        self.tokenize_conversation = remote.tokenize_conversation

    @property
    def model(self):
        return self._model

    @property
    def config(self):
        return self.model.config

    @property
    def tokenizer(self):
        return self.model.tokenizer

    @property
    def device(self):
        return self._device

    @property
    def batch_size(self):
        return 1

    def loglikelihood(self, requests):
        raise NotImplementedError("Loglikelihood is not implemented for LongViLA-R1")

    @torch.inference_mode()
    def generate_until(self, requests):
        res = []
        for request in tqdm(requests, disable=self.rank != 0, desc="Model Responding"):
            context, gen_kwargs, doc_to_visual, doc_id, task, split = request.args
            failure = VIDEO_DECODE_ERROR
            try:
                visuals = doc_to_visual(self.task_dict[task][split][doc_id])
                frames, _ = load_video_clip(visuals[0], self.max_frames, self.fps)
                failure = GENERATION_ERROR
                prompt = THINKING_PROMPT.format(question=context) if self.thinking else context
                conversation = [{"from": "human", "value": "<vila/video>" + prompt}]
                if type(self.model.encoders["video"]).__name__ == "TSPVideoEncoder":
                    frames.extend([frames[-1]] * (-len(frames) % 4))
                input_ids = self.tokenize_conversation(
                    conversation, self.tokenizer, add_generation_prompt=True,
                ).unsqueeze(0).to(self.device)
                pixels = self.process_images(frames, self.model.vision_tower.image_processor, self.config).half()
                generate_kwargs = dict(max_new_tokens=1024, do_sample=False, use_cache=True)
                generate_kwargs.update(gen_kwargs)
                until = generate_kwargs.pop("until", []) or []
                if not generate_kwargs["do_sample"]:
                    for key in ("temperature", "top_p", "top_k"):
                        generate_kwargs.pop(key, None)
                output_ids = self.model.generate(
                    input_ids=input_ids, media={"video": [pixels]}, media_config={"video": {}},
                    **generate_kwargs,
                )
                answer = self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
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
        raise NotImplementedError("Multi-round generation is not implemented for LongViLA-R1")
