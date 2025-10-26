# finetune_whisper.py
# Fine-tune Whisper on a local Hugging Face Dataset (saved to disk) with low-VRAM options.
# Compatible with: transformers==4.54.1, datasets==4.0.0, peft==0.17.1, accelerate==1.9.0, bitsandbytes==0.47.0, torch==2.8.0
# --- Add near the top imports ---
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import inspect
import os
import argparse
from dataclasses import dataclass
from typing import Any, Dict, List, Union

import torch
from torch.utils.data import DataLoader

from datasets import load_from_disk, Audio
from transformers import (
    AutoModelForSpeechSeq2Seq,
    WhisperProcessor,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)

# PEFT (LoRA)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers.utils.quantization_config import BitsAndBytesConfig


def _decode_ids(tok, ids):
    # helper: pretty-print token-ids
    return " ".join(tok.convert_ids_to_tokens([i for _, i in ids]))


def verify_whisper_prompt(processor, model, lang: str, task: str = "transcribe"):
    """
    1) Build the expected prompt ids via the *processor*.
    2) Check that model will use language/task from generation_config, not legacy forced ids.
    3) Ensure decoder_start_token_id is <|startoftranscript|>.
    4) Print a compact summary so we can see exactly what will be prefixed.
    """
    tok = processor.tokenizer

    # 1) what the processor says the prompt *should* be:
    exp_ids = processor.get_decoder_prompt_ids(language=lang, task=task)
    exp_str = _decode_ids(tok, exp_ids)

    # 2) ensure we’re on the modern path (no legacy forced ids)
    legacy = (
        model.config.forced_decoder_ids,
        model.generation_config.forced_decoder_ids,
    )
    if any(v is not None for v in legacy):
        print(
            "[WARN] legacy forced_decoder_ids still set; clearing them for language/task prompt."
        )
        model.config.forced_decoder_ids = None
        model.generation_config.forced_decoder_ids = None

    # 3) sanity on decoder_start_token_id
    sot_id = tok.convert_tokens_to_ids("<|startoftranscript|>")
    if model.config.decoder_start_token_id != sot_id:
        print(
            f"[INFO] setting decoder_start_token_id -> <|startoftranscript|> ({sot_id})"
        )
        model.config.decoder_start_token_id = sot_id

    # 4) show final effective plan
    print("[PROMPT] generation_config.language     :", model.generation_config.language)
    print("[PROMPT] generation_config.task         :", model.generation_config.task)
    print("[PROMPT] expected decoder prompt tokens :", exp_str)
    print(
        "[PROMPT] pad/eos ids                    :",
        model.generation_config.pad_token_id,
        model.generation_config.eos_token_id,
    )


# ---------------------------
# Args / Config
# ---------------------------
def parse_args():
    p = argparse.ArgumentParser("Fine-tune Whisper with LoRA/quant + low-VRAM settings")
    # Data / model
    p.add_argument(
        "--model_name",
        type=str,
        default="openai/whisper-small",
        help="Pretrained Whisper repo or local path (e.g., openai/whisper-large-v2)",
    )
    p.add_argument(
        "--dataset_path",
        type=str,
        required=True,
        help="Path to DatasetDict saved with datasets.save_to_disk(...)",
    )
    p.add_argument("--output_dir", type=str, default="./whisper_finetune")
    p.add_argument(
        "--language",
        type=str,
        default=None,
        help="Language code (e.g., 'en'). Optional; useful for multilingual models.",
    )

    # Fine-tuning mode
    p.add_argument("--use_lora", action="store_true", help="Enable LoRA via PEFT")
    p.add_argument(
        "--bits",
        type=int,
        choices=[32, 8, 4],
        default=32,
        help="Weight quantization: 32 (no quant), 8 (int8), 4 (NF4/QLoRA)",
    )

    # Precision / memory
    p.add_argument(
        "--fp16",
        action="store_true",
        help="Use FP16 mixed precision (2070 Super: use this)",
    )
    p.add_argument(
        "--bf16", action="store_true", help="Use BF16 if supported (not on 2070S)"
    )
    p.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Enable gradient checkpointing (saves VRAM, slower). Recommended for large models.",
    )
    # Training hyperparams
    p.add_argument(
        "--batch_size", type=int, default=4, help="Per-device train batch size"
    )
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)
    p.add_argument("--learning_rate", type=float, default=1e-3)
    p.add_argument("--num_epochs", type=int, default=3)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--logging_steps", type=int, default=50)
    p.add_argument("--save_epochs", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to a checkpoint to resume from",
    )

    p.add_argument(
        "--processed_path",
        type=str,
        default=None,
        help="If set, load/save the filtered+mapped dataset here to skip recomputation next runs.",
    )
    p.add_argument(
        "--force_reprocess",
        action="store_true",
        help="Ignore any existing processed dataset and recompute.",
    )

    p.add_argument(
        "--max_procs",
        type=int,
        default=8,
        help="Maximum number of processes to use for processing.",
    )

    return p.parse_args()


# ---------------------------
# Data collator
# ---------------------------
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any  # WhisperProcessor

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        # Stack input_features (already fixed-length log-Mel frames from feature extractor)
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )

        # Pad labels to longest sequence, then mask pads as -100 for CE loss
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch["attention_mask"].ne(1), -100
        )

        # Drop BOS if present as first token (Whisper adds its own BOS at decode start)
        tok = self.processor.tokenizer
        if labels.size(1) > 0 and (labels[:, 0] == tok.bos_token_id).all():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return {"input_features": batch["input_features"], "labels": labels}


# ---------------------------
# Dataset loading
# ---------------------------
def load_or_build_dataset(args):

    from transformers import WhisperProcessor

    task = "transcribe"
    processor = (
        WhisperProcessor.from_pretrained(
            args.model_name, language=args.language, task=task
        )
        if args.language
        else WhisperProcessor.from_pretrained(args.model_name, task=task)
    )
    fe, tok = processor.feature_extractor, processor.tokenizer

    # 1) If a processed dataset exists and we're not forcing, reuse it.
    if (
        args.processed_path
        and os.path.isdir(args.processed_path)
        and not args.force_reprocess
    ):
        print(f"[INFO] Loading processed dataset from {args.processed_path}")
        return load_from_disk(args.processed_path), processor

    # 2) Else build from raw-on-disk and persist (optional).
    print(f"[INFO] Building processed dataset from {args.dataset_path}")
    ds = load_from_disk(args.dataset_path)

    # (A) Basic filters
    MIN_SEC = 0.05

    def basic_filter(ex):
        ok_dur = (
            ("duration" in ex)
            and (ex["duration"] is not None)
            and (ex["duration"] > MIN_SEC)
        )
        ok_txt = (
            ("text" in ex)
            and (ex["text"] is not None)
            and (str(ex["text"]).strip() != "")
        )
        return bool(ok_dur and ok_txt)

    for split in list(ds.keys()):
        ds[split] = ds[split].filter(basic_filter)

    # (B) Decode validation to drop corrupt/zero-frames
    from datasets import Audio

    ds = ds.cast_column("audio", Audio(sampling_rate=16000))
    bad_rows = {k: [] for k in ds.keys()}

    def can_decode(ex, idx=None):
        try:
            _ = ex["audio"]["array"]  # triggers actual decode
            return True
        except Exception as e:
            rec = {"idx": idx}
            for key in ("chunk_id", "source_file"):
                if key in ex and ex[key] is not None:
                    rec[key] = ex[key]
            rec["err"] = str(e)[:200]
            bad_rows[current_split].append(rec)
            return False

    for split in list(ds.keys()):
        current_split = split
        ds[split] = ds[split].filter(
            can_decode, with_indices=True, num_proc=args.max_procs
        )
        if bad_rows[split]:
            os.makedirs(args.output_dir, exist_ok=True)
            path = os.path.join(args.output_dir, f"bad_audio_{split}.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                for r in bad_rows[split]:
                    f.write(__import__("json").dumps(r, ensure_ascii=False) + "\n")
            print(
                f"[WARN] Dropped {len(bad_rows[split])} bad rows in {split}. Details -> {path}"
            )

    # (C) Map -> features (fail-safe)

    sample_split = "train" if "train" in ds else list(ds.keys())[0]
    orig_cols = list(ds[sample_split].column_names)

    def prepare_example_safe(ex):
        try:
            a = ex["audio"]
            ex["input_features"] = fe(
                a["array"], sampling_rate=a["sampling_rate"]
            ).input_features[0]
            ex["labels"] = tok(ex["text"]).input_ids
            ex["_keep"] = True
        except Exception as e:
            ex["_keep"] = False
            ex["_prep_err"] = str(e)[:200]
        return ex

    for split in list(ds.keys()):
        ds[split] = ds[split].map(
            prepare_example_safe, num_proc=args.max_procs, load_from_cache_file=True
        )
        before = len(ds[split])
        # After your map() that adds "_keep"
        keep_mask = ds[split]["_keep"]  # loads one boolean column
        keep_idx = [i for i, k in enumerate(keep_mask) if k]
        ds[split] = ds[split].select(keep_idx)  # drop non-kept rows in one shot

        after = len(ds[split])
        if before != after:
            print(
                f"[WARN] Dropped {before - after} rows during feature prep in {split}"
            )
        # clean temp cols & remove original columns
        tmp_cols = [c for c in ["_keep", "_prep_err"] if c in ds[split].column_names]
        if tmp_cols:
            ds[split] = ds[split].remove_columns(tmp_cols)
        drop_cols = [c for c in orig_cols if c not in ("input_features", "labels")]
        if drop_cols:
            ds[split] = ds[split].remove_columns(
                [c for c in drop_cols if c in ds[split].column_names]
            )

    # 3) Save processed dataset for next runs
    if args.processed_path:
        os.makedirs(args.processed_path, exist_ok=True)
        ds.save_to_disk(args.processed_path)
        print(f"[INFO] Saved processed dataset to {args.processed_path}")
    return ds, processor


# ---------------------------
# Custom Whisper Trainer
# ---------------------------
class WhisperTrainer(Seq2SeqTrainer):
    def _prepare_inputs(self, inputs):
        # Let HF do all usual tensor moves/casting first
        inputs = super()._prepare_inputs(inputs)
        # Whisper encodes audio via `input_features` (not `input_ids`).
        # In some version combos, PEFT/Trainer inject `input_ids` & `attention_mask`.
        if "input_features" in inputs:
            inputs.pop("input_ids", None)
            inputs.pop("attention_mask", None)
        return inputs


def patch_strip_unexpected_kwargs(model):
    """
    Patch the underlying Whisper `forward` to ignore any unexpected kwargs
    (e.g., input_ids, attention_mask, inputs_embeds, etc.). Works with PEFT-wrapped models.
    """
    # unwrap PEFT to the base model that actually defines `forward`
    base = model
    for attr in ("get_base_model", "base_model"):
        try:
            candidate = getattr(base, attr)
            base = candidate() if callable(candidate) else candidate
        except Exception:
            pass

    orig_forward = base.forward
    sig = inspect.signature(orig_forward)
    allowed = set(sig.parameters.keys())

    def patched_forward(*args, **kwargs):
        # keep only what the true Whisper forward can accept
        filtered = {k: v for k, v in kwargs.items() if k in allowed}
        return orig_forward(*args, **filtered)

    base.forward = patched_forward
    return model

def load_whisper_quantized_with_float_head(args):
    # Build BnB config
    if args.bits == 8:
        bnb_cfg = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_threshold=6.0,
            llm_int8_has_fp16_weight=True,
        )
        qkwargs = {"quantization_config": bnb_cfg, "device_map": "auto"}
    elif args.bits == 4:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,   # 2070S -> fp16 compute
            bnb_4bit_use_double_quant=True,
        )
        qkwargs = {"quantization_config": bnb_cfg, "device_map": "auto"}
    else:
        return AutoModelForSpeechSeq2Seq.from_pretrained(args.model_name)

    # 1) quantized backbone
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model_name, **qkwargs)

    # 2) load a small float reference on CPU only
    with torch.device("cpu"):
        ref = AutoModelForSpeechSeq2Seq.from_pretrained(
            args.model_name,
            torch_dtype=torch.float16,             # fp16 is plenty for head
            low_cpu_mem_usage=True,
            device_map={"": "cpu"},
        )

    # 3) swap out logits projection: Whisper uses `proj_out` (not lm_head)
    with torch.no_grad():
        in_f, out_f = ref.proj_out.in_features, ref.proj_out.out_features
        new_proj = torch.nn.Linear(in_f, out_f, bias=False, dtype=torch.float16)
        new_proj.weight.copy_(ref.proj_out.weight.data.to(torch.float16))
        model.proj_out = new_proj  # <- replace quantized head with float head
        model.proj_out.to("cuda")

        # (optional but often stabilizes early decode) swap decoder embeddings too
        try:
            emb_w = ref.model.decoder.embed_tokens.weight.data.to(torch.float16)
            new_emb = torch.nn.Embedding(
                num_embeddings=emb_w.shape[0],
                embedding_dim=emb_w.shape[1],
                dtype=torch.float16,
            )
            new_emb.weight.copy_(emb_w)
            model.model.decoder.embed_tokens = new_emb
            model.model.decoder.embed_tokens.to("cuda")
        except Exception:
            pass

    del ref
    return model.to("cuda")
# ---------------------------
# Main
# ---------------------------
def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    # -------- Dataset loading --------
    # Expecting a DatasetDict at dataset_path with splits train/validation/test; columns: audio (Audio), text (str), ...
    ds, processor = load_or_build_dataset(args)

    # -------- Data collator --------
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor)

    # -------- Model loading (quantization-aware) --------
    model = load_whisper_quantized_with_float_head(args)

    # -------- Gradient checkpointing (pre-LoRA) --------
    # If not quantized but you still want GC, enable directly on the model.
    if args.gradient_checkpointing and args.bits == 32:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False  # needed for GC

    # -------- Prepare for k-bit training (PEFT helper) --------
    # For 8-bit/4-bit, cast critical layers to fp32 + enable GC hooks safely.
    if args.bits in (4, 8):
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=args.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        model.config.use_cache = False  # suppress warning with GC

        # Whisper-specific: ensure encoder.conv1 output keeps grad
        try:

            def _mk_req_grad(_, __, out):
                out.requires_grad_(True)

            model.model.encoder.conv1.register_forward_hook(_mk_req_grad)
        except Exception:
            pass  # structure differences across variants

    # -------- LoRA (PEFT) --------
    if args.use_lora:
        lora_cfg = LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            target_modules=[
                "q_proj",
                "v_proj",
            ],  # attention proj modules in Whisper blocks
            bias="none",
            task_type="SEQ_2_SEQ_LM",
        )
        model = get_peft_model(model, lora_cfg)
        try:
            model.print_trainable_parameters()
        except Exception:
            pass

    # ---- Whisper specials & prompting (correct for Whisper) ----
    tok = processor.tokenizer
    lang = args.language or "en"

    sot_id = tok.convert_tokens_to_ids("<|startoftranscript|>")  # expected 50258
    eos_id = tok.convert_tokens_to_ids("<|endoftext|>")  # expected 50257
    pad_id = (
        tok.pad_token_id if tok.pad_token_id is not None else eos_id
    )  # Whisper often sets PAD==EOS

    # set on both config objects
    model.config.decoder_start_token_id = sot_id
    model.generation_config.decoder_start_token_id = sot_id
    model.config.eos_token_id = eos_id
    model.generation_config.eos_token_id = eos_id
    model.config.pad_token_id = pad_id
    model.generation_config.pad_token_id = pad_id

    # new prompting path (post-PR 28687)
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    model.generation_config.language = lang
    model.generation_config.task = "transcribe"
    model.generation_config.no_timestamps = True

    print(
        f"[SPECIALS] sot={sot_id} eos={eos_id} pad={pad_id}  (note: eos may equal pad for Whisper)"
    )

    verify_whisper_prompt(processor, model, lang, "transcribe")

    # -------- Training args --------
    # 2070 Super: FP16 yes, BF16 no.
    use_bf16 = bool(
        args.bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    )

    model = patch_strip_unexpected_kwargs(model)

    train_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        logging_strategy="steps",
        logging_first_step=True,
        lr_scheduler_type="cosine",
        warmup_ratio=0.06,  # or warmup_steps 300–500
        logging_steps=args.logging_steps,
        # strategies
        save_strategy="epoch",
        eval_strategy="epoch" if "validation" in ds else "no",  # <-- rename here
        # precision
        fp16=bool(args.fp16 and torch.cuda.is_available()),
        bf16=use_bf16,
        # logging / misc
        report_to=["tensorboard"],
        remove_unused_columns=False,  # important with PEFT + custom collator
        label_names=["labels"],  # ensure Trainer passes labels
        dataloader_num_workers=args.max_procs,
    )

    # -------- Save-only-PEFT callback (keeps checkpoints small) --------
    save_callbacks = []
    from transformers import TrainerCallback
    if args.use_lora:

        class SavePeftModelCallback(TrainerCallback):
            def on_save(self, args, state, control, **kwargs):
                ckpt_folder = os.path.join(
                    args.output_dir, f"checkpoint-{state.global_step}"
                )
                peft_path = os.path.join(ckpt_folder, "adapter_model")
                try:
                    kwargs["model"].save_pretrained(peft_path)
                except Exception:
                    pass
                # Optionally prune the full-model file (not needed when using adapters)
                for fname in ["pytorch_model.bin", "model.safetensors"]:
                    fpath = os.path.join(ckpt_folder, fname)
                    if os.path.exists(fpath):
                        try:
                            os.remove(fpath)
                        except Exception:
                            pass
                return control

        save_callbacks = [SavePeftModelCallback()]

    class SampleDecodeLogger(TrainerCallback):
        """
        Every `log_every` optimizer steps:
        - Generate on a fixed tiny subset from train/eval
        - Print to stdout
        - Log as text to TensorBoard under tags `samples/train` / `samples/val`
        """

        def __init__(
            self,
            processor,
            train_dataset,
            eval_dataset=None,
            log_every=200,
            max_new_tokens=128,
            num_samples=2,
        ):
            self.processor = processor
            self.train_idxs = list(range(min(num_samples, len(train_dataset))))
            self.eval_idxs = (
                list(range(min(num_samples, len(eval_dataset))))
                if eval_dataset is not None
                else []
            )
            self.log_every = log_every
            self.max_new_tokens = max_new_tokens
            self.writer = None  # lazy
            self.train_dataset = train_dataset
            self.eval_dataset = eval_dataset

        def _ensure_writer(self, args):
            if self.writer is None:
                os.makedirs(args.logging_dir, exist_ok=True)
                self.writer = SummaryWriter(log_dir=args.logging_dir)

        @torch.no_grad()
        def _run_decode_block(self, model, device, dataset, idxs, global_step, tag):
            if not idxs:
                return
            # Build a tiny batch
            feats = []
            labels = []
            for i in idxs:
                ex = dataset[i]
                feats.append(torch.tensor(ex["input_features"]))
                labels.append(ex["labels"])
            input_features = torch.stack(feats).to(device)
            # Generate (fp16 autocast if available)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                gen = model.generate(
                    input_features=input_features,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    min_new_tokens=1,
                )

            # Decode preds and refs
            tok = self.processor.tokenizer
            # Replace -100 in labels for decoding
            padsafe = [np.array(l, dtype=np.int64) for l in labels]
            for arr in padsafe:
                arr[arr == -100] = tok.pad_token_id
            pred_txts = self.processor.tokenizer.batch_decode(
                gen.cpu().numpy(), skip_special_tokens=True
            )
            ref_txts = self.processor.tokenizer.batch_decode(
                padsafe, skip_special_tokens=True
            )
            # Print & TB log
            lines = []
            for k, (p, r) in enumerate(zip(pred_txts, ref_txts)):
                line = f"[{tag}] step={global_step} ex#{k}\n  PRED: {p}\n  REF : {r}"
                print(line, flush=True)
                lines.append(line)
            if self.writer:
                self.writer.add_text(f"samples/{tag}", "\n\n".join(lines), global_step)

        def on_log(self, args, state, control, model=None, **kwargs):
            # Only run on main process and at your chosen cadence
            if not state.is_local_process_zero:
                return
            if state.global_step == 0 or (state.global_step % self.log_every != 0):
                return
            self._ensure_writer(args)
            device = next(model.parameters()).device
            self._run_decode_block(
                model,
                device,
                self.train_dataset,
                self.train_idxs,
                state.global_step,
                "train",
            )
            if self.eval_dataset is not None:
                self._run_decode_block(
                    model,
                    device,
                    self.eval_dataset,
                    self.eval_idxs,
                    state.global_step,
                    "val",
                )

    for split in list(ds.keys()):
        cols = ds[split].column_names
        keep = {"input_features", "labels"}
        drop = [c for c in cols if c not in keep]
        if drop:
            ds[split] = ds[split].remove_columns(drop)

    sample_cb = SampleDecodeLogger(
        processor=processor,
        train_dataset=ds["train"],
        eval_dataset=ds.get("validation") if "validation" in ds else None,
        log_every=2,  # tweak as you prefer
        max_new_tokens=128,
        num_samples=2,
    )

    # -------- Trainer --------
    trainer = WhisperTrainer(
        model=model,
        args=train_args,
        train_dataset=ds["train"],
        eval_dataset=ds.get("validation") if "validation" in ds else None,
        data_collator=data_collator,
        processing_class=processor,
        # tokenizer=processor.tokenizer,  # harmless and enables future decoding utilities
        callbacks=(save_callbacks if save_callbacks else []) + [sample_cb],
    )

    # Disable cache during training if LoRA/GC active (avoids warning)
    if args.use_lora:
        model.config.use_cache = False

    # -------- Train --------
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    # -------- Final save --------
    if args.use_lora:
        # Save only adapters
        model.save_pretrained(os.path.join(args.output_dir, "adapter_model"))
    else:
        # Save full finetuned model
        trainer.save_model(args.output_dir)

    # Save processor (tokenizer + feature extractor) for inference
    processor.save_pretrained(args.output_dir)

    print("\n[Done] Training complete.")
    if args.use_lora:
        print(f"Adapters saved to: {os.path.join(args.output_dir, 'adapter_model')}")
    print(f"Processor saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
