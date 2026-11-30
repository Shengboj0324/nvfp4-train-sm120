"""Fine-tune a Hugging Face causal LM in NVFP4 on an RTX 50 GPU, then export it for 4-bit serving with vLLM.

    python examples/hf_finetune.py --model Qwen/Qwen2.5-0.5B --steps 300 --out runs/qwen_nvfp4
    python examples/hf_finetune.py --model Qwen/Qwen2.5-0.5B --steps 300 --precision bf16 --out runs/qwen_bf16
    vllm serve runs/qwen_nvfp4/nvfp4                      # the exported 4-bit checkpoint (NVIDIA ModelOpt format)

Continued pretraining on TinyStories (the GPT-2 token files of experiments/prepare_tinystories.py, decoded and
re-tokenized with the model's tokenizer) or on any UTF-8 text file (--text). Writes, under --out:
    log.jsonl         training loss, tokens/s, validation loss (the model's own forward; for NVFP4 also in BF16)
    val_windows.pt    the validation token windows (for tools/vllm_eval.py)
    nvfp4/            the 4-bit checkpoint (--precision nvfp4), from nvfp4.hf.export_vllm
    bf16/             the trained model as a plain BF16 checkpoint (both precisions)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch


def load_text(a) -> tuple[str, str]:
    if a.text:
        t = open(a.text, encoding="utf-8").read()
        cut = int(len(t) * 0.98)
        return t[:cut], t[cut:]
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    data = os.environ.get("NVFP4_DATA", os.path.expanduser("~/nvfp4_data"))
    tr = np.memmap(os.path.join(data, "train.bin"), dtype=np.uint16, mode="r")[: a.train_gpt2_tokens]
    va = np.memmap(os.path.join(data, "val.bin"), dtype=np.uint16, mode="r")[: a.val_gpt2_tokens]
    return enc.decode(tr.tolist()), enc.decode(va.tolist())


def windows(ids: torch.Tensor, seq: int) -> torch.Tensor:
    n = (ids.numel() - 1) // seq
    return ids[: n * seq].view(n, seq)


def evaluate(model, val: torch.Tensor, batch: int) -> float:
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for i in range(0, val.shape[0], batch):
            x = val[i:i + batch].cuda()
            tot += model(input_ids=x, labels=x).loss.item() * x.shape[0]
            n += x.shape[0]
    model.train()
    return tot / n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--precision", choices=["nvfp4", "bf16"], default="nvfp4")
    ap.add_argument("--recipe", choices=["two_term", "nvidia"], default="two_term")
    ap.add_argument("--bf16-last-layers", type=int, default=2)
    ap.add_argument("--bf16-tail", type=float, default=0.0, help="fraction of the last steps run in BF16")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--val-windows", type=int, default=64)
    ap.add_argument("--calib-batches", type=int, default=16)
    ap.add_argument("--text", help="UTF-8 text file instead of TinyStories")
    ap.add_argument("--train-gpt2-tokens", type=int, default=4_000_000)
    ap.add_argument("--val-gpt2-tokens", type=int, default=200_000)
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    import nvfp4
    import nvfp4.hf
    from nvfp4 import ops

    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    tr_text, va_text = load_text(a)
    tr = windows(torch.tensor(tok(tr_text)["input_ids"], dtype=torch.long), a.seq)
    val = windows(torch.tensor(tok(va_text)["input_ids"], dtype=torch.long), a.seq)[: a.val_windows]
    torch.save(val, os.path.join(a.out, "val_windows.pt"))
    print(f"train windows {tr.shape[0]} x {a.seq}, val windows {val.shape[0]}")

    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32, attn_implementation="sdpa").cuda()
    if a.precision == "nvfp4":
        recipe = nvfp4.Recipe.two_term() if a.recipe == "two_term" else nvfp4.Recipe.nvidia()
        names = nvfp4.hf.prepare(model, recipe=recipe, bf16_last_layers=a.bf16_last_layers,
                                 fuse_wgrad_accumulation=True, cache_weight_quantization=True)
        print(f"NVFP4 layers: {len(names)} ({recipe})")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95), fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    log = open(os.path.join(a.out, "log.jsonl"), "w")

    def record(d):
        print(json.dumps(d))
        log.write(json.dumps(d) + "\n")
        log.flush()

    record({"step": 0, "val": evaluate(model, val, a.batch)})
    g = torch.Generator().manual_seed(a.seed + 1)
    tail_start = int(a.steps * (1 - a.bf16_tail)) if a.bf16_tail > 0 else a.steps + 1
    t0, toks = time.time(), 0
    for step in range(1, a.steps + 1):
        if step == tail_start and a.precision == "nvfp4":
            ops.set_high_precision(True)
            record({"step": step, "event": "bf16 tail"})
        for _ in range(a.accum):
            x = tr[torch.randint(0, tr.shape[0], (a.batch,), generator=g)].cuda(non_blocking=True)
            with torch.autocast("cuda", torch.bfloat16):
                loss = model(input_ids=x, labels=x).loss / a.accum
            loss.backward()
            toks += x.numel()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 10 == 0:
            torch.cuda.synchronize()
            record({"step": step, "loss": loss.item() * a.accum, "tok_s": round(toks / (time.time() - t0)),
                    "lr": sched.get_last_lr()[0]})
            t0, toks = time.time(), 0
        if step % a.eval_every == 0 or step == a.steps:
            record({"step": step, "val": evaluate(model, val, a.batch)})
    ops.set_high_precision(False)
    final = {"step": a.steps, "final_val": evaluate(model, val, a.batch)}
    if a.precision == "nvfp4":
        ops.set_high_precision(True)
        final["final_val_bf16_forward"] = evaluate(model, val, a.batch)
        ops.set_high_precision(False)
        if recipe.fprop_terms == 2:  # what a 4-bit server computes: one-term activations
            nvfp4.set_recipe(model, nvfp4.Recipe.nvidia())
            final["final_val_one_term_forward"] = evaluate(model, val, a.batch)
            nvfp4.set_recipe(model, recipe)
        if not a.no_export:
            calib = [{"input_ids": tr[i * a.batch:(i + 1) * a.batch].cuda()} for i in range(a.calib_batches)]
            info = nvfp4.hf.export_vllm(model, os.path.join(a.out, "nvfp4"), calib, tokenizer=tok)
            final["exported_quantized_layers"] = len(info["quantized"])
        nvfp4.hf.unprepare(model)
    record(final)
    model.to(torch.bfloat16).save_pretrained(os.path.join(a.out, "bf16"))
    tok.save_pretrained(os.path.join(a.out, "bf16"))
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
