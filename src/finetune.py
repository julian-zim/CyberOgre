"""QLoRA finetuning of the base model on the chat dataset.

The base model is loaded in 4-bit (NF4) and only small LoRA adapter matrices
are trained, which keeps a 3B model well within 8 GB VRAM. Loss is computed on
the predicted message only, not on the context.

Usage:  python finetune.py [--resume]
"""
import argparse
import json

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

import config
from prompt_format import build_completion, build_prompt


class ValidationEarlyStopping(EarlyStoppingCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        super().on_train_begin(args, state, control, **kwargs)
        # Checkpoints created before early stopping have no state for this callback.
        state.stateful_callbacks.setdefault(type(self).__name__, self.state())

    def on_step_end(self, args, state, control, **kwargs):
        # Older Transformers versions save the last step without evaluating it.
        if state.global_step == state.max_steps:
            control.should_evaluate = True
            control.should_save = True


def make_encoder(tokenizer, participants: list[str]):
    max_seq_len = config.MAX_SEQ_LEN

    def tokenize(text: str) -> list[int]:
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    empty_prompt = build_prompt([], participants)
    if len(tokenize(tokenizer.apply_chat_template(
        empty_prompt, tokenize=False, add_generation_prompt=True,
    ))) >= max_seq_len:
        raise ValueError(
            "The system prompt leaves no room for a reply. "
            "Check that the chat export uses consistent sender names and review MAX_SEQ_LEN."
        )

    def encode(sample: dict) -> dict:
        context = sample["context"]
        completion = build_completion(sample["response"]["sender"], sample["response"]["text"])
        while True:
            prompt_msgs = build_prompt(context, participants)
            prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
            full_text = tokenizer.apply_chat_template(prompt_msgs + [completion], tokenize=False)
            prompt_ids = tokenize(prompt_text)
            if not full_text.startswith(prompt_text):
                raise ValueError("The chat template must place the generated reply after the prompt.")
            completion_ids = tokenize(full_text[len(prompt_text):])
            if len(prompt_ids) + len(completion_ids) <= max_seq_len or not context:
                break
            context = context[1:]   # drop the oldest message and retry

        completion_ids = completion_ids[:max_seq_len - len(prompt_ids)]
        if not completion_ids:
            raise ValueError("The chat template produced no reply tokens to train on.")
        input_ids = prompt_ids + completion_ids
        labels = [-100] * len(prompt_ids) + completion_ids
        return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}

    return encode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resume", action="store_true", help="resume from the latest checkpoint")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available — install a CUDA build of PyTorch (see README).")

    participants = json.loads(config.PARTICIPANTS_FILE.read_text(encoding="utf-8"))

    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL_DIR)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    encoder = make_encoder(tokenizer, participants)
    raw = load_dataset("json", data_files={"train": str(config.TRAIN_FILE), "validation": str(config.VAL_FILE)})
    dataset = raw.map(encoder, remove_columns=raw["train"].column_names)

    use_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Training precision: {'bf16' if use_bf16 else 'fp16'}")
    model = AutoModelForCausalLM.from_pretrained(
        config.BASE_MODEL_DIR,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        ),
        dtype=compute_dtype,
        device_map={"": 0},
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=config.LORA_TARGET_MODULES,
        task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=str(config.CHECKPOINT_DIR),
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE,
        gradient_accumulation_steps=config.GRAD_ACCUM_STEPS,
        learning_rate=config.LEARNING_RATE,
        num_train_epochs=config.NUM_EPOCHS,
        warmup_steps=config.WARMUP_STEPS,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        fp16=not use_bf16,
        bf16=use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=config.LOGGING_STEPS,
        eval_strategy="steps",
        eval_steps=config.EVAL_STEPS,
        save_strategy="steps",
        save_steps=config.EVAL_STEPS,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        restore_callback_states_from_checkpoint=True,
        remove_unused_columns=False,
        report_to="none",
        seed=config.SEED,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8),
        callbacks=[ValidationEarlyStopping(
            early_stopping_patience=config.EARLY_STOPPING_PATIENCE,
            early_stopping_threshold=config.EARLY_STOPPING_MIN_DELTA,
        )],
    )
    if scaler := trainer.accelerator.scaler:
        scaler.load_state_dict({**scaler.state_dict(), "scale": config.FP16_INIT_SCALE})
    trainer.train(resume_from_checkpoint=True if args.resume else None)

    if trainer.state.best_model_checkpoint is not None:
        print(f"Best validation loss: {trainer.state.best_metric:.4f} ({trainer.state.best_model_checkpoint})")
    model.save_pretrained(config.ADAPTER_DIR)
    tokenizer.save_pretrained(config.ADAPTER_DIR)
    print(f"LoRA adapter saved to {config.ADAPTER_DIR}")


if __name__ == "__main__":
    main()
