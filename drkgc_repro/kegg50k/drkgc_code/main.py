import os
import argparse

import bitsandbytes as bnb
import torch

import transformers
from transformers import AutoConfig,  GenerationConfig
from transformers import AutoTokenizer, LlamaTokenizer, PreTrainedTokenizer
from transformers import AutoModelForCausalLM, LlamaForCausalLM
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer, HfArgumentParser
from transformers import set_seed, Seq2SeqTrainer, BitsAndBytesConfig


from peft.tuners.lora import LoraLayer
from peft import LoraConfig, get_peft_model, PeftModelForCausalLM, prepare_model_for_kbit_training

from arguments import Arguments, FinetuningArguments, GenerationArguments
from data import make_data_module
from model import GraphEnhancer, DrKGC

def get_accelerate_model(args, config, pretrained_model_class):
    device_map = 'auto' if os.environ.get('LOCAL_RANK') is None else {'': int(os.environ.get('LOCAL_RANK', '0'))}
    
   
    if args.use_quant:
        compute_dtype = torch.bfloat16 
        model = pretrained_model_class.from_pretrained(
            args.model_name_or_path,
            config=config,
            device_map='auto',
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=args.bits == 4,
                load_in_8bit=args.bits == 8,
                llm_int8_threshold=6.0,
                llm_int8_has_fp16_weight=False,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=args.double_quant,
                bnb_4bit_quant_type=args.quant_type,
            ),
            torch_dtype=torch.bfloat16,
        )
    else:
        model = pretrained_model_class.from_pretrained(
            args.model_name_or_path, 
            config=config,
            low_cpu_mem_usage=True, 
            device_map=device_map, 
        )

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=args.use_quant)
    
    if args.model_type == "llama":
        config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
    elif args.model_type == "mistral":
        config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "lm_head",
            ],
)
        
    model = get_peft_model(model, config)

    for name, module in model.named_modules():
        if isinstance(module, LoraLayer):
            module = module.to(torch.bfloat16)
        if 'norm' in name:
            module = module.to(torch.float32)
        if 'lm_head' in name or 'embed_tokens' in name:
            if hasattr(module, 'weight'):
                if module.weight.dtype == torch.float32:
                    module = module.to(torch.bfloat16)
    return model

        

class SavePeftModelCallback(transformers.TrainerCallback):
    KEEP_FILES = {
        "adapter_model.bin",
        "adapter_config.json",
        "graph_model.bin",
        "README.md",
    }

    def on_save(self, args, state, control, **kwargs):
        if state.best_model_checkpoint is not None:
            checkpoint_folder = state.best_model_checkpoint
            print(f"Saving the best checkpoint to: {checkpoint_folder}")
        else:
            checkpoint_folder = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
            print(f"Saving checkpoint at step {state.global_step} to: {checkpoint_folder}")

        peft_model_path = checkpoint_folder
        kwargs["model"].save_pretrained(peft_model_path)

        # Comment out this code if need training status
        for file_name in os.listdir(checkpoint_folder):
            if file_name not in self.KEEP_FILES:
                os.remove(os.path.join(checkpoint_folder, file_name))

    def on_train_end(self, args, state, control, **kwargs):
        checkpoint_folder = os.path.join(args.output_dir, "checkpoint-final")
        print(f"Saving the final checkpoint to: {checkpoint_folder}")

        peft_model_path = checkpoint_folder
        kwargs["model"].save_pretrained(peft_model_path)




def drkgc_rank(ex, pred):
    """Rank rule of the original infer.py Evaluator.ranking_metrics."""
    target, rank, topk_names = ex['output'], ex['rank'], ex['rank_entities']
    if target == pred:
        return 1
    if pred not in set(topk_names) or topk_names.index(pred) >= rank:
        rank += 1
    return rank


class EarlyStoppingOnValid(transformers.TrainerCallback):
    """[Kegg50k repro] Paper App. A.5: 15 epochs with early stopping. At every epoch end, greedy-decode
    the held-out valid queries exactly like infer.py, compute the same MRR, keep the best epoch in
    <output_dir>/checkpoint-best and stop after `patience` epochs without improvement."""

    def __init__(self, args, tokenizer, eval_ds, generation_config):
        self.args, self.tokenizer, self.eval_ds = args, tokenizer, eval_ds
        self.generation_config = GenerationConfig(**generation_config.to_dict())
        self.generation_config.eos_token_id = tokenizer.eos_token_id
        self.generation_config.bos_token_id = tokenizer.bos_token_id
        self.best, self.bad = -1.0, 0
        self.log_path = os.path.join(args.output_dir, 'valid_metrics.jsonl')

    @torch.no_grad()
    def evaluate(self, model):
        import numpy as np, json, time
        was_training = model.training
        model.eval()
        ranks, t0 = [], time.time()
        for ex in self.eval_ds:
            input_ids = self.tokenizer(ex['input'], return_tensors='pt').input_ids.cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model.generate(
                    input_ids=input_ids,
                    query_ids=torch.LongTensor([ex['query_entity_id']]).cuda(),
                    entity_ids=torch.LongTensor([ex['rank_entities_id']]).cuda(),
                    subgraph=[ex['subgraph']] if 'subgraph' in ex else None,
                    generation_config=self.generation_config,
                )
            pred = self.tokenizer.decode(out.sequences[0], skip_special_tokens=True).strip()
            ranks.append(drkgc_rank(ex, pred))
        ranks = np.array(ranks, dtype=float)
        if was_training:
            model.train()
        return {'mrr': float(np.mean(1. / ranks)), 'hits1': float(np.mean(ranks <= 1)),
                'hits3': float(np.mean(ranks <= 3)), 'hits10': float(np.mean(ranks <= 10)),
                'n': len(ranks), 'eval_seconds': round(time.time() - t0, 1)}

    def on_epoch_end(self, args, state, control, **kwargs):
        import json
        model = kwargs['model']
        m = self.evaluate(model)
        m.update({'epoch': round(state.epoch or 0, 3), 'step': state.global_step})
        improved = m['mrr'] > self.best
        if improved:
            self.best, self.bad = m['mrr'], 0
            model.save_pretrained(os.path.join(self.args.output_dir, 'checkpoint-best'))
        else:
            self.bad += 1
        m.update({'best_mrr': self.best, 'improved': improved})
        print(f"[valid] {m}", flush=True)
        with open(self.log_path, 'a') as f:
            f.write(json.dumps(m) + '\n')
        if self.bad >= self.args.early_stopping_patience:
            print(f"[valid] early stopping after {self.bad} epochs without improvement", flush=True)
            control.should_training_stop = True
        return control


def train():
    set_seed(3407)

    hfparser = HfArgumentParser((Arguments, FinetuningArguments, GenerationArguments))
    (data_args, training_args, generation_args, _) = hfparser.parse_args_into_dataclasses(return_remaining_strings=True)
    training_args.generation_config = GenerationConfig(**vars(generation_args))
    args = argparse.Namespace(**vars(data_args), **vars(training_args))
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"Load LLM: {args.model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(data_args.model_name_or_path, use_fast=False)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.add_tokens(['[QUERY]', '[ENTITY]', '[RELATION]'])

    model_config = AutoConfig.from_pretrained(args.model_name_or_path)
    
    if args.model_type == "llama":
        model = get_accelerate_model(args, model_config, LlamaForCausalLM)
    elif args.model_type == "mistral":
        model = get_accelerate_model(args, model_config, AutoModelForCausalLM)
    model.config.use_cache = False

    kge_embedding = torch.load(args.kge_embedding_path)
    kge_embedding_dim = kge_embedding.shape[1]
    llm_config = model.config
    # [Kegg50k repro] was GraphEnhancer(kge_embedding, kge_embedding_dim, 4, 128, 1, 1024, ...)
    embed_model = GraphEnhancer(kge_embedding, kge_embedding_dim, args.num_rels, args.gnn_hidden_dim,
                                args.gnn_num_hidden_layers, args.adapter_size, llm_config.hidden_size, llm_config.hidden_act)
    model = DrKGC(tokenizer, model, embed_model)

    data_module = make_data_module(args, tokenizer)

    trainer = Seq2SeqTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        **data_module,
    )

    trainer.add_callback(SavePeftModelCallback)
    if args.early_stopping_patience > 0:
        trainer.add_callback(EarlyStoppingOnValid(args, tokenizer, data_module['eval_dataset'],
                                                  training_args.generation_config))

    # Training
    train_result = trainer.train()
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state() 

if __name__ == '__main__':
    train()

