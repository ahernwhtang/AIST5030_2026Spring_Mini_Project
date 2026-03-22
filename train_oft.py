# train_oft_fixed.py
import os
import torch
import argparse
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)
from datasets import load_dataset
from peft import get_peft_model, OFTConfig, TaskType
from sklearn.metrics import accuracy_score, f1_score
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--dataset_name", type=str, default="glue")
    parser.add_argument("--dataset_config", type=str, default="sst2")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--gradient_accumulation", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--oft_r", type=int, default=8)
    parser.add_argument("--oft_eps", type=float, default=6e-5)
    parser.add_argument("--coft", action="store_true")
    parser.add_argument("--block_share", action="store_true")
    parser.add_argument("--output_dir", type=str, default="./results")
    parser.add_argument("--use_fp16", action="store_true", default=True)
    parser.add_argument("--use_bf16", action="store_true", default=False)
    parser.add_argument("--subset_ratio", type=float, default=1.0)
    
    return parser.parse_args()

def main():
    args = parse_args()
        
    os.environ["TOKENIZERS_PARALLELISM"] = "false"   
    os.makedirs(args.output_dir, exist_ok=True)
    
    dataset = load_dataset(args.dataset_name, args.dataset_config)
    if args.subset_ratio < 1.0:
        original_train_size = len(dataset["train"])
        new_train_size = int(original_train_size * args.subset_ratio)
        dataset["train"] = dataset["train"].shuffle(seed=42).select(range(new_train_size))
        print(f"Using {args.subset_ratio*100}% dataset")
        print(f"Original: {original_train_size:,} samples")
        print(f"New: {new_train_size:,} samples")
    else:
        print(f"Using the whole: {len(dataset['train']):,} samples")
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    def tokenize_function(examples):
        return tokenizer(
            examples["sentence"],
            truncation=True,
            padding="max_length",
            max_length=args.max_length
        )

    tokenized_datasets = dataset.map(tokenize_function, batched=True)
    tokenized_datasets = tokenized_datasets.remove_columns(["sentence", "idx"])
    tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
    tokenized_datasets.set_format("torch")
    
    torch_dtype = torch.float32  # It seems FP16 will lead to error.
    
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        ignore_mismatched_sizes=True
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Original parameters size: {total_params:,} ({total_params/1e9:.2f}B)")
    
    target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]

    
    oft_config = OFTConfig(
        r=args.oft_r,
        target_modules=target_modules,
        task_type=TaskType.SEQ_CLS,
        coft=args.coft,
        eps=args.oft_eps,
        block_share=args.block_share,
        init_weights=True,
    )

    model = get_peft_model(model, oft_config)
    model = model.to(torch.float32)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Fine-tuned parameters size: {trainable_params:,} ({trainable_params/1e6:.2f}M)")
    print(f"Fine-tune efficiency: {trainable_params/total_params*100:.4f}%")

        

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name_clean = args.model_name.replace("/", "_")
    
    if args.subset_ratio < 1.0:
        output_dir = f"{args.output_dir}/{model_name_clean}_{args.dataset_config}_{int(args.subset_ratio*100)}pct_{timestamp}"
    else:
        output_dir = f"{args.output_dir}/{model_name_clean}_{args.dataset_config}_{timestamp}"
    

    
    if args.subset_ratio < 1.0:
        logging_steps_value = 5 
        eval_steps_value = 10
    else:
        logging_steps_value = 50
        eval_steps_value = 50

    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="steps",
        eval_steps=eval_steps_value,
        save_strategy="steps",
        save_steps=eval_steps_value,
        logging_strategy="steps",
        logging_steps=logging_steps_value,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        num_train_epochs=args.num_epochs,
        weight_decay=0.01,
        warmup_ratio=0.1,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        report_to="none",
        save_total_limit=2,
        fp16=False,
        bf16=False,
        dataloader_num_workers=4,
        logging_dir=f"{output_dir}/logs",
        remove_unused_columns=False,
    )
    

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        acc = accuracy_score(labels, predictions)
        f1 = f1_score(labels, predictions, average="binary")
        return {"accuracy": acc, "f1": f1}
    
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    
    trainer.train()
    

    model.save_pretrained(f"{output_dir}/oft_adapter")
    tokenizer.save_pretrained(f"{output_dir}/oft_adapter")



    log_history = trainer.state.log_history
    train_steps = []
    train_losses = []
    eval_steps = []
    eval_accs = []
    
    for log in log_history:
        if "loss" in log and log.get("loss") is not None:
            train_steps.append(log["step"])
            train_losses.append(log["loss"])
        if "eval_accuracy" in log:
            eval_steps.append(log["step"])
            eval_accs.append(log["eval_accuracy"])
    
    if train_steps:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        ax1.plot(train_steps, train_losses, 'b-', linewidth=2)
        ax1.set_xlabel('Step')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training Loss')
        ax1.grid(True)
        
        if eval_steps:
            ax2.plot(eval_steps, eval_accs, 'r-o', linewidth=2, markersize=6)
            ax2.set_xlabel('Step')
            ax2.set_ylabel('Accuracy')
            ax2.set_title('Validation Accuracy')
            ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/training_curves.png", dpi=150)
        print(f"✓ Curves saved to: {output_dir}/training_curves.png")
    

    eval_results = trainer.evaluate()
    print("\n" + "=" * 70)

    print(f"Model seaved to: {output_dir}")
    print(f"Acc: {eval_results['eval_accuracy']:.4f}")
    print(f"F1: {eval_results['eval_f1']:.4f}")
    print("=" * 70)

if __name__ == "__main__":
    main()