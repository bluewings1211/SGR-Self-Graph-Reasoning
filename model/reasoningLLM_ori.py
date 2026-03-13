import torch
import torch.nn as nn
import pandas as pd
import json
import os
import re
from typing import List, Dict, Any, Optional
import numpy as np
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training, PeftModel
)
from unsloth import FastLanguageModel
import contextlib
import torch.nn.functional as F

HF_TOKEN = os.environ.get("HUGGINGFACE_HUB_TOKEN")
if HF_TOKEN is None:
    print("⚠️  HUGGINGFACE_HUB_TOKEN 未設定（公開模型可選，但建議設定以避免下載限流）")
    HF_TOKEN = None  # 允許為 None，公開模型可以不需要 token

_container_model_path = "/workspace/models/Qwen3.5-27B"
_local_model_path = os.path.expanduser("~/models/Qwen3.5-27B")

model_path = {
    "llama_3b": "meta-llama/Llama-3.2-3B-Instruct",
    "llama_8b": "meta-llama/Meta-Llama-3-8B-Instruct",
    "llama_70b": "meta-llama/Llama-3.3-70B-Instruct",
    "qwen3_coder_next": "Qwen/Qwen3-Coder-Next",
    "qwen3_5_27b": _container_model_path if os.path.exists(_container_model_path) else _local_model_path,
}


class ReasoningLLM(nn.Module):
    def __init__(
        self,
        args,
        model_name: str = None,
        device: str = "auto"
    ):
        super().__init__()
        self.args = args
        self.model_name = model_name or args.llm_model_name
        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = args.max_txt_len
        self.max_new_tokens = args.max_new_tokens
        
        # Set LoRA config (used by non-Unsloth models)
        self.lora_config = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                target_modules=args.lora_target_modules,
                lora_dropout=args.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
            )

        # Load the model and tokenizer
        self.model = self.load_model()

    def load_model(self):
        print(f"Loading model: {self.model_name}")
        
        # get model path
        model_path_str = model_path[self.model_name]
        print(f"Model: {model_path_str}")
        
        # load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path_str,
            trust_remote_code=True,
            padding_side="left",
            token=HF_TOKEN  # 使用 token 參數加速下載
        )
        
        # set pad_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        # load base model
        if self.model_name == "llama_70b":
            model_kwargs = {
                "dtype": "auto",
                "load_in_8bit": True,
                "low_cpu_mem_usage": True,
                "trust_remote_code": True,
            }

        elif self.model_name == "qwen2.5_72b":
            model_kwargs = {
                "dtype": "auto",
                "load_in_4bit": True,
                "low_cpu_mem_usage": True,
                "trust_remote_code": True,
            }

        elif self.model_name == "qwen3_coder_next":
            # Qwen3-Coder-Next 80B (MoE 512 experts)
            # 雙節點 DeepSpeed ZeRO-3：BF16 分片，不需量化
            # 單節點量化方案已棄用（BnB NF4 在 40% 處 OOM，AWQ materialized ~118GB）
            model_kwargs = {
                "torch_dtype": torch.bfloat16,
                "low_cpu_mem_usage": True,
                "trust_remote_code": True,
            }

        elif self.model_name == "qwen3_5_27b":
            # Qwen3.5-27B via Unsloth: NF4 QLoRA + fla (~16GB base on DGX Spark 119GB)
            # BF16 LoRA OOM'd at step 1636 due to unified memory + gradient offloading
            model_path_str = model_path[self.model_name]
            print(f"Loading Qwen3.5-27B via Unsloth FastLanguageModel (NF4): {model_path_str}")

            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_path_str,
                max_seq_length=self.args.max_txt_len,
                dtype=torch.bfloat16,
                load_in_4bit=True,
                trust_remote_code=True,
            )
            # Unsloth returns a Processor for VL models; extract raw tokenizer for text-only SGR
            if hasattr(tokenizer, 'tokenizer'):
                self.tokenizer = tokenizer.tokenizer
            else:
                self.tokenizer = tokenizer

            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            if self.args.mode:  # LoRA fine-tuning mode
                print(">>> Unsloth LoRA")
                model = FastLanguageModel.get_peft_model(
                    model,
                    r=self.args.lora_r,
                    lora_alpha=self.args.lora_alpha,
                    target_modules=self.args.lora_target_modules,
                    lora_dropout=self.args.lora_dropout,
                    bias="none",
                    use_gradient_checkpointing=True,  # NOT "unsloth" — CPU offload harmful on unified memory
                )
                model.print_trainable_parameters()
            else:
                print(">>> No Lora")
                for param in model.parameters():
                    param.requires_grad = False

            return model

        else:
            model_kwargs = {
                "dtype": torch.float16,
                "low_cpu_mem_usage": True,
                "trust_remote_code": True,
            }

        # DeepSpeed ZeRO-3 管理權重分片，不設 device_map
        _ds_active = False
        try:
            import torch.distributed as dist
            _ds_active = dist.is_initialized()
        except Exception:
            pass

        if _ds_active:
            print("DeepSpeed ZeRO-3 active: skipping device_map (DS manages sharding)")
        elif "device_map" in model_kwargs:
            print(f"Using pre-configured device_map: {model_kwargs['device_map']}")
        elif self.device == "cuda" and torch.cuda.is_available():
            num_devices = torch.cuda.device_count()
            print(f"Number of GPUs: {num_devices}\n")
            for i in range(num_devices):
                props = torch.cuda.get_device_properties(i)
                total_mem = props.total_memory / (1024**3)
                print(f"GPU {i}: {props.name}, Total Memory: {total_mem:.2f} GiB")

            max_memory = {}
            for i in range(num_devices):
                total_memory = torch.cuda.get_device_properties(i).total_memory // (1024 ** 3)
                max_memory[i] = f"{max(total_memory - 15, 2)}GiB"
            model_kwargs["device_map"] = "auto"
            model_kwargs["max_memory"] = max_memory
            print(f"Max memory config: {max_memory}")
        else:
            model_kwargs["device_map"] = None
            
        # DeepSpeed ZeRO-3: 用 zero.Init() 在載入時分片，避免單節點 OOM
        if _ds_active:
            import deepspeed
            import gc
            import subprocess

            # 載入前清理記憶體
            gc.collect()
            torch.cuda.empty_cache()
            # Drop page cache to maximize available memory
            try:
                subprocess.run(["bash", "-c", "sync && echo 3 > /proc/sys/vm/drop_caches"],
                              capture_output=True, timeout=5)
                print("Dropped page caches before model loading")
            except Exception:
                pass

            with deepspeed.zero.Init(config_dict_or_path=self.args.deepspeed):
                model = AutoModelForCausalLM.from_pretrained(
                    model_path_str,
                    token=HF_TOKEN,
                    use_safetensors=True,
                    **model_kwargs
                )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_path_str,
                token=HF_TOKEN,
                **model_kwargs
            )

        # model.resize_token_embeddings(len(self.tokenizer))
        
        # prepare_model_for_kbit_training only needed for quantized models
        if hasattr(model, "is_quantized") and model.is_quantized:
            model = prepare_model_for_kbit_training(model)

        model.gradient_checkpointing_enable()

        if self.args.mode:
            print(">>> Lora")
            model = get_peft_model(model, self.lora_config)
            model.print_trainable_parameters()
        else:
            print(">>> No Lora")
            for param in model.parameters():
                param.requires_grad = False

        return model
    
    def maybe_autocast(self, dtype=torch.float16):
        enable_autocast = self.device.startswith("cuda")
        if enable_autocast:
            return torch.cuda.amp.autocast(dtype=dtype)
        else:
            return contextlib.nullcontext()
    
    def __call__(self, batch):
        return self.forward(batch)

    def _is_qwen_model(self):
        return "qwen" in self.model_name.lower()

    def _find_assistant_start(self, input_ids):
        if self._is_qwen_model():
            assistant_token = self.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        else:
            assistant_token = self.tokenizer.encode("<|start_header_id|>assistant<|end_header_id|>\n\n", add_special_tokens=False)

        for i in range(len(input_ids) - len(assistant_token) + 1):
            if torch.equal(input_ids[i:i+len(assistant_token)], torch.tensor(assistant_token).to(input_ids.device)):
                return i + len(assistant_token)
        return -1


    def forward(self, batch):
        input_texts = batch['input_text']
        target_texts = batch['target_text']

        if self._is_qwen_model():
            full_texts = [
                f"<|im_start|>user\n{input_text}<|im_end|>\n"
                f"<|im_start|>assistant\n{target_text}<|im_end|>\n"
                for input_text, target_text in zip(input_texts, target_texts)
            ]
        else:
            full_texts = [
                f"<|start_header_id|>user<|end_header_id|>\n\n{input_text}<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>\n\n{target_text}<|eot_id|>"
                for input_text, target_text in zip(input_texts, target_texts)
            ]
        
        inputs = self.tokenizer(
            full_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        ).to(self.device)
            
        labels = inputs.input_ids.clone()
        
        # mask input part
        for i, input_ids in enumerate(inputs.input_ids):
            assistant_start = self._find_assistant_start(input_ids)
            if assistant_start >= 0:
                labels[i, :assistant_start] = -100
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        outputs = self.model(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            labels=labels,
            use_cache=False,
            return_dict=True
        )

        return {"loss": outputs.loss}

    def inference(self, data):
        input_texts = data['input_text']

        if self._is_qwen_model():
            prompts = [
                f"<|im_start|>user\n{text}<|im_end|>\n"
                f"<|im_start|>assistant\n"
                for text in input_texts
            ]
        else:
            prompts = [
                f"<|start_header_id|>user<|end_header_id|>\n\n{text}<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>\n\n"
                for text in input_texts
            ]

        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.2,
                early_stopping=True
            )

        generated_texts = [
            self.tokenizer.decode(ids[inputs.input_ids.shape[1]:], skip_special_tokens=False)
            for ids in outputs
        ]
        
        gen_texts = [self._clean_generated_text(text) for text in generated_texts]

        reasoning_list, answer_list = [], []
        for text in gen_texts:
            answer_match = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
            reasoning_match = re.search(r'<reasoning>(.*?)</reasoning>', text, re.DOTALL)
            answer_list.append(answer_match.group(1).strip() if answer_match else "")
            reasoning_list.append(reasoning_match.group(1).strip() if reasoning_match else "")

        return {
            "output_text": gen_texts,
            "answer": answer_list,
            "reasoning": reasoning_list
        }
    
    def save_lora(self, save_dir: str):
        if not hasattr(self.model, "save_pretrained"):
            raise ValueError("Model does not support save_pretrained. "
                             "Make sure you are using a PEFT model with LoRA.")
        self.model.save_pretrained(save_dir)
        self.tokenizer.save_pretrained(save_dir)
        print(f"[LoRA] adapter saved to {save_dir}")

    def load_lora_weights(self, ckpt_dir: str):
        """Load LoRA adapter weights from a checkpoint directory (in-place)."""
        from peft import set_peft_model_state_dict
        import safetensors.torch
        weights_path = os.path.join(ckpt_dir, "adapter_model.safetensors")
        if os.path.exists(weights_path):
            state_dict = safetensors.torch.load_file(weights_path, device=str(self.device))
        else:
            bin_path = os.path.join(ckpt_dir, "adapter_model.bin")
            state_dict = torch.load(bin_path, map_location=self.device, weights_only=True)
        set_peft_model_state_dict(self.model, state_dict)
        print(f"[LoRA] weights loaded from {ckpt_dir}")


    def load_lora(self, lora_dir: str):
        # print(f"[LoRA] Loading base model: {self.model_name}")
        # base_model = AutoModelForCausalLM.from_pretrained(
        #     model_path[self.model_name],
        #     torch_dtype=torch.float16,
        #     trust_remote_code=True,
        #     device_map="auto" if self.device == "cuda" else None
        # )

        # print(f"[LoRA] Loading lora adapter from {lora_dir}")
        # model = PeftModel.from_pretrained(base_model, lora_dir)

        # model = model.merge_and_unload()
        # model.eval()

        # self.model = model
        # self.tokenizer = AutoTokenizer.from_pretrained(lora_dir, trust_remote_code=True)
        print(f"[LoRA] Loading tokenizer from LoRA dir")
        tokenizer = AutoTokenizer.from_pretrained(
            model_path[self.model_name],
            trust_remote_code=True,
            padding_side="left",
            token=HF_TOKEN  # 使用 token 參數加速下載
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            
        print(f"[LoRA] Loading base model: {self.model_name}")
        base_model = AutoModelForCausalLM.from_pretrained(
            model_path[self.model_name],
            torch_dtype=torch.float16,
            trust_remote_code=True,
            device_map="auto" if self.device == "cuda" else None,
            token=HF_TOKEN  # 使用 token 參數加速下載
        )
        
        base_model.resize_token_embeddings(len(tokenizer))

        print(f"[LoRA] Loading lora adapter from {lora_dir}")
        model = PeftModel.from_pretrained(base_model, lora_dir)

        model = model.merge_and_unload()
        model.eval()

        self.model = model
        self.tokenizer = tokenizer

    def load_lora_train(self, lora_dir: str):
        print(f"[LoRA] Loading base model: {self.model_name}")

        base_model = AutoModelForCausalLM.from_pretrained(
            model_path[self.model_name],
            torch_dtype=torch.float16,
            trust_remote_code=True,
            device_map="auto" if self.device == "cuda" else None,
            token=HF_TOKEN  # 使用 token 參數加速下載
        )

        print(f"[LoRA] Loading lora adapter from {lora_dir}")
        
        model = PeftModel.from_pretrained(base_model, lora_dir, is_trainable=True)
        model.train()

        self.model = model

    def get_hf_model(self):
        return self.model
    
    def _clean_generated_text(self, text):
        special_tokens = [
            '<|start_header_id|>', '<|end_header_id|>',
            '<|eot_id|>', '<|end_of_text|>',
            '<|im_start|>', '<|im_end|>',  # Qwen 格式
        ]
        
        for token in special_tokens:
            text = text.replace(token, '')
        
        text = re.sub(r'\n+', '\n', text)
        text = re.sub(r'[ \t]+', ' ', text)
        text = text.strip()
        
        if text.startswith((': ', '：', '\n')):
            text = text.lstrip(': ：\n')
        
        return text



