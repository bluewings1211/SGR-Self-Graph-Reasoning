import gc
import itertools
import json
import shutil
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import safetensors.torch
from sklearn.metrics import accuracy_score
import pandas as pd
from transformers import get_cosine_schedule_with_warmup

# Mid-epoch checkpoint interval (steps). Default 500.
DEFAULT_CHECKPOINT_STEPS = 500

# Number of inference batches during evaluation (generate is memory-heavy).
DEFAULT_EVAL_INFERENCE_BATCHES = 5

# Maximum number of mid-epoch checkpoints to keep per epoch.
MAX_MID_EPOCH_CHECKPOINTS = 2


class Trainer:
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        args,
        ds_config=None
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.args = args
        self.use_deepspeed = ds_config is not None
        self.checkpoint_steps = getattr(args, 'checkpoint_steps', DEFAULT_CHECKPOINT_STEPS)
        self.eval_inference_batches = getattr(args, 'eval_inference_batches', DEFAULT_EVAL_INFERENCE_BATCHES)

        # create output directory
        os.makedirs(args.output_dir, exist_ok=True)

        if self.use_deepspeed:
            import deepspeed
            # DeepSpeed Engine 取代手動 optimizer + scheduler
            self.model_engine, self.optimizer, _, self.scheduler = deepspeed.initialize(
                model=model.model,  # 底層 HF 模型
                config=ds_config,
                model_parameters=[p for p in model.model.parameters() if p.requires_grad],
            )
            # 替換底層模型為 DS engine，保留 ReasoningLLM wrapper
            self.model.model = self.model_engine
        else:
            # 原始手動 optimizer + scheduler
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=args.learning_rate,
                weight_decay=args.weight_decay
            )
            num_training_steps = len(self.train_loader) * args.num_epochs
            num_warmup_steps = int(args.warmup * num_training_steps)
            self.scheduler = get_cosine_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps,
            )

    def _ckpt_base_dir(self):
        return f'{self.args.output_dir}/{self.args.project_name}_{self.args.seed}_{self.args.llm_model_name}'

    def _save_checkpoint(self, ckpt_dir, epoch, step, train_loss, best_val_loss, patience_counter, save_optimizer=False):
        """Save LoRA weights + trainer state. Optionally save optimizer/scheduler for mid-epoch resume."""
        self.model.save_lora(ckpt_dir)

        state = {
            "epoch": epoch,
            "step": step,
            "train_loss": train_loss,
            "best_val_loss": best_val_loss,
            "patience_counter": patience_counter,
        }

        if save_optimizer and not self.use_deepspeed:
            # Save optimizer state via safetensors (memory-efficient, no pickle copy)
            opt_state = self.optimizer.state_dict()
            # Flatten optimizer state tensors for safetensors
            opt_tensors = {}
            opt_metadata = {"param_groups": json.dumps(opt_state["param_groups"])}
            for param_id, param_state in opt_state["state"].items():
                for key, val in param_state.items():
                    if isinstance(val, torch.Tensor):
                        opt_tensors[f"state.{param_id}.{key}"] = val
                    else:
                        opt_metadata[f"state.{param_id}.{key}"] = json.dumps(val)
            if opt_tensors:
                safetensors.torch.save_file(opt_tensors, os.path.join(ckpt_dir, "optimizer.safetensors"))
            state["has_optimizer"] = True
            state["optimizer_metadata"] = opt_metadata

            # Scheduler state (small, just JSON)
            state["scheduler_state"] = self.scheduler.state_dict()

        state_path = os.path.join(ckpt_dir, "trainer_state.json")
        with open(state_path, "w") as f:
            json.dump(state, f, indent=2)
        print(f"[Checkpoint] Saved to {ckpt_dir} (epoch {epoch+1}, step {step})")

    def _cleanup_old_mid_epoch_checkpoints(self, epoch):
        """Keep only the latest N mid-epoch checkpoints for the given epoch to save disk/page-cache."""
        base = self._ckpt_base_dir()
        if not os.path.exists(base):
            return
        prefix = f"checkpoint-epoch-{epoch+1}-step-"
        mid_ckpts = sorted(
            [d for d in os.listdir(base) if d.startswith(prefix)],
            key=lambda name: int(name.split("-")[-1]),
        )
        to_remove = mid_ckpts[:-MAX_MID_EPOCH_CHECKPOINTS] if len(mid_ckpts) > MAX_MID_EPOCH_CHECKPOINTS else []
        for name in to_remove:
            path = os.path.join(base, name)
            shutil.rmtree(path, ignore_errors=True)
            print(f"[Checkpoint] Removed old mid-epoch checkpoint: {name}")

    def _find_latest_checkpoint(self):
        """Find the latest checkpoint directory (epoch or mid-epoch)."""
        base = self._ckpt_base_dir()
        if not os.path.exists(base):
            return None, None
        ckpts = [d for d in os.listdir(base) if d.startswith("checkpoint-")]
        if not ckpts:
            return None, None

        def _ckpt_sort_key(name):
            # checkpoint-epoch-2 → (2, 999999)
            # checkpoint-epoch-1-step-2000 → (1, 2000)
            parts = name.split("-")
            epoch = int(parts[2])
            step = int(parts[4]) if len(parts) > 4 else 999999
            return (epoch, step)

        latest = max(ckpts, key=_ckpt_sort_key)
        ckpt_dir = os.path.join(base, latest)
        state_path = os.path.join(ckpt_dir, "trainer_state.json")
        if not os.path.exists(state_path):
            return None, None
        with open(state_path) as f:
            state = json.load(f)
        return ckpt_dir, state

    def _load_optimizer_checkpoint(self, ckpt_dir, state):
        """Load optimizer + scheduler state from checkpoint."""
        opt_path = os.path.join(ckpt_dir, "optimizer.safetensors")
        if not os.path.exists(opt_path):
            return False

        metadata = state.get("optimizer_metadata", {})
        param_groups = json.loads(metadata["param_groups"])

        opt_tensors = safetensors.torch.load_file(opt_path, device=str(self.model.device))
        # Reconstruct optimizer state dict
        opt_state = {}
        for key, tensor in opt_tensors.items():
            # key format: "state.{param_id}.{name}"
            _, param_id, name = key.split(".", 2)
            param_id = int(param_id)
            if param_id not in opt_state:
                opt_state[param_id] = {}
            opt_state[param_id][name] = tensor

        # Restore non-tensor state values (e.g., step count)
        for meta_key, meta_val in metadata.items():
            if meta_key.startswith("state."):
                _, param_id, name = meta_key.split(".", 2)
                param_id = int(param_id)
                if param_id not in opt_state:
                    opt_state[param_id] = {}
                opt_state[param_id][name] = json.loads(meta_val)

        self.optimizer.load_state_dict({"state": opt_state, "param_groups": param_groups})

        # Scheduler
        if "scheduler_state" in state:
            self.scheduler.load_state_dict(state["scheduler_state"])

        return True

    def train(self, resume=True):
        """train model"""
        self.model.train()
        best_val_loss = float('inf')
        patience_counter = 0
        start_epoch = 0
        resume_step = 0  # 0 = start from beginning of epoch
        local_rank = int(os.environ.get("LOCAL_RANK", 0))

        # Resume from checkpoint if available
        if resume:
            ckpt_dir, state = self._find_latest_checkpoint()
            if state is not None:
                saved_step = state.get("step", -1)
                is_epoch_end = (saved_step == -1 or saved_step >= len(self.train_loader) - 1)

                if is_epoch_end:
                    # Epoch-end checkpoint: start next epoch
                    start_epoch = state["epoch"] + 1
                    resume_step = 0
                else:
                    # Mid-epoch checkpoint: resume within same epoch
                    start_epoch = state["epoch"]
                    resume_step = saved_step + 1

                best_val_loss = state.get("best_val_loss", float('inf'))
                patience_counter = state.get("patience_counter", 0)

                if local_rank == 0:
                    print(f"[Resume] Loading checkpoint from {ckpt_dir}")
                self.model.load_lora_weights(ckpt_dir)

                # Load optimizer/scheduler if available, otherwise fast-forward
                if state.get("has_optimizer") and self._load_optimizer_checkpoint(ckpt_dir, state):
                    if local_rank == 0:
                        print(f"[Resume] Optimizer + scheduler restored from checkpoint")
                else:
                    steps_to_skip = start_epoch * len(self.train_loader) + resume_step
                    if local_rank == 0:
                        print(f"[Resume] Fast-forwarding scheduler {steps_to_skip} steps")
                    for _ in range(steps_to_skip):
                        self.scheduler.step()

                if local_rank == 0:
                    if resume_step > 0:
                        print(f"[Resume] Epoch {start_epoch+1}, step {resume_step}/{len(self.train_loader)}")
                    else:
                        print(f"[Resume] Epoch {start_epoch+1}/{self.args.num_epochs}")

        for epoch in range(start_epoch, self.args.num_epochs):
            if local_rank == 0:
                print(f"Epoch {epoch+1}/{self.args.num_epochs}")

            # DistributedSampler 需要設定 epoch 以確保每個 epoch 的 shuffle 不同
            if hasattr(self.train_loader, 'sampler') and hasattr(self.train_loader.sampler, 'set_epoch'):
                self.train_loader.sampler.set_epoch(epoch)

            skip_steps = resume_step if epoch == start_epoch else 0
            train_loss = self.train_epoch(epoch, best_val_loss, patience_counter, skip_steps=skip_steps)
            if local_rank == 0:
                print(f"Training Loss: {train_loss:.4f}")

            # [Scheme A] Save epoch checkpoint (before eval — eval can crash)
            if local_rank == 0:
                ckpt_dir = os.path.join(self._ckpt_base_dir(), f'checkpoint-epoch-{epoch+1}')
                self._save_checkpoint(ckpt_dir, epoch, len(self.train_loader) - 1,
                                      train_loss, best_val_loss, patience_counter,
                                      save_optimizer=True)

            # evaluate (memory-heavy due to generate; clean up afterwards)
            if self.val_loader:
                val_loss, samples, acc = self.evaluate()
                # Force release KV cache and generate tensors to prevent OOM on unified memory
                gc.collect()
                torch.cuda.empty_cache()
                if local_rank == 0:
                    print(f"Validation Loss: {val_loss:.4f}")
                    print(f"Validation Accuracy: {acc*100:.2f}%")

                    for s in samples:
                        print("Input:", s["input"])
                        print("Target:", s["target"])
                        print("Generated:", s["generated"])
                        print("="*80)

                # save best model
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    if local_rank == 0:
                        self.model.save_lora(os.path.join(self._ckpt_base_dir(), 'best_model'))
                else:
                    patience_counter += 1

                # early stopping
                if patience_counter >= self.args.patience:
                    if local_rank == 0:
                        print("Early stopping triggered")
                    break

    def train_epoch(self, epoch, best_val_loss, patience_counter, skip_steps=0):
        """train one epoch"""
        self.model.train()
        total_loss = 0
        local_rank = int(os.environ.get("LOCAL_RANK", 0))

        if self.use_deepspeed:
            # DeepSpeed 管理 gradient accumulation、clipping、optimizer step
            for step, batch in enumerate(tqdm(self.train_loader, desc="Training")):
                outputs = self.model(batch)
                loss = outputs["loss"]

                self.model_engine.backward(loss)
                self.model_engine.step()
                total_loss += loss.item()
        else:
            # 原始手動訓練邏輯
            self.optimizer.zero_grad()
            remaining_steps = len(self.train_loader) - skip_steps
            loader_iter = itertools.islice(enumerate(self.train_loader), skip_steps, None)
            for step, batch in tqdm(loader_iter, desc="Training",
                                    initial=0, total=remaining_steps):
                outputs = self.model(batch)
                loss = outputs["loss"] / self.args.grad_steps

                loss.backward()

                if (step + 1) % self.args.grad_steps == 0 or (step + 1) == len(self.train_loader):
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()

                total_loss += loss.item() * self.args.grad_steps

                # [Scheme C] Mid-epoch checkpoint
                if (self.checkpoint_steps > 0
                        and (step + 1) % self.checkpoint_steps == 0
                        and (step + 1) < len(self.train_loader)
                        and local_rank == 0):
                    ckpt_dir = os.path.join(self._ckpt_base_dir(),
                                            f'checkpoint-epoch-{epoch+1}-step-{step+1}')
                    avg_so_far = total_loss / (step + 1 - skip_steps)
                    self._save_checkpoint(ckpt_dir, epoch, step, avg_so_far,
                                          best_val_loss, patience_counter,
                                          save_optimizer=True)
                    self._cleanup_old_mid_epoch_checkpoints(epoch)

        processed_steps = len(self.train_loader) - skip_steps
        avg_loss = total_loss / max(processed_steps, 1)
        return avg_loss

    def evaluate(self):
        """evaluate model"""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        generations = []

        correct = 0
        total = 0

        with torch.no_grad():
            for i, batch in enumerate(tqdm(self.val_loader, desc="Evaluating")):
                try:
                    outputs = self.model(batch)
                except RuntimeError as e:
                    if "Sizes of tensors must match" in str(e):
                        print(f"  [WARN] Skipping eval batch {i} due to tensor shape mismatch: {e}")
                        continue
                    raise
                loss = outputs["loss"]
                total_loss += loss.item()
                num_batches += 1

                input_texts = batch["input_text"]
                target_texts = batch["target_text"]
                labels = batch["label"]
                if i < self.eval_inference_batches:
                    outputs = self.model.inference(batch)

                    for ans, label in zip(outputs['answer'], labels):
                        if ans.strip() == label.strip():
                            correct += 1
                        total += 1

                    for inp, tgt, gen in zip(input_texts, target_texts, outputs['output_text']):
                        generations.append({
                            "input": inp,
                            "target": tgt,
                            "generated": gen,
                        })

        acc = correct / total if total > 0 else 0.0

        return total_loss / max(num_batches, 1), generations, acc

    def compute_metrics(self, predictions, labels):
        """calculate metrics"""
        # parse predictions and labels
        parsed_preds = []
        parsed_labels = []

        for pred, label in zip(predictions, labels):
            # convert to int
            try:
                pred_answer = int(pred)
                true_answer = int(label)
            except ValueError:
                # if conversion fails, count as wrong prediction
                pred_answer = -1
                true_answer = -1

            parsed_preds.append(pred_answer)
            parsed_labels.append(true_answer)

        # calculate accuracy using sklearn
        accuracy = accuracy_score(parsed_labels, parsed_preds)

        return {
            'accuracy': accuracy
        }
