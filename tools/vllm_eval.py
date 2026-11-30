"""Validation loss of a checkpoint as vLLM serves it (run in an environment with vLLM installed).

    python tools/vllm_eval.py runs/qwen_nvfp4/nvfp4 runs/qwen_nvfp4/val_windows.pt
    python tools/vllm_eval.py runs/qwen_nvfp4/bf16  runs/qwen_nvfp4/val_windows.pt

Scores every token of the windows (int64 [n, seq], e.g. examples/hf_finetune.py's val_windows.pt) with vLLM's
prompt log-probs and prints the mean negative log-likelihood per predicted token -- the same quantity as a Hugging
Face model's loss on those windows -- and the quantization method vLLM chose (modelopt_fp4 for an NVFP4 export).
"""
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("windows")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    a = ap.parse_args()

    import torch
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    wins = torch.load(a.windows)
    llm = LLM(model=a.checkpoint, dtype="bfloat16", gpu_memory_utilization=a.gpu_memory_utilization,
              max_model_len=int(wins.shape[1]) + 8, enforce_eager=True, seed=0)
    quant = llm.llm_engine.model_config.quantization
    sp = SamplingParams(max_tokens=1, prompt_logprobs=0, detokenize=False)
    outs = llm.generate([TokensPrompt(prompt_token_ids=w.tolist()) for w in wins], sp)
    nll, n = 0.0, 0
    for w, o in zip(wins.tolist(), outs):
        for tok, lp in zip(w[1:], o.prompt_logprobs[1:]):
            nll -= lp[tok].logprob
            n += 1
    res = {"checkpoint": a.checkpoint, "quantization": quant, "tokens": n, "val_loss": nll / n}
    print(json.dumps(res))
    with open(os.path.join(a.checkpoint, "vllm_eval.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
