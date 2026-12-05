"""Run from Zero-G: python bench.py {model,qwen4b} {dense,packed}."""
import gc, json, os, statistics, sys, time
from pathlib import Path
os.environ['CUDA_CACHE_PATH'] = str(Path('cuda-cache').resolve())
os.environ['HF_HOME'] = str(Path('hf-cache').resolve())
os.environ['HF_HUB_OFFLINE'] = '1'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from gpu import Kernels, PackedLinear

directory, mode = sys.argv[1:]
assert mode in ('dense','packed','vector','selective','borrow','compact')
texts = [
    'Water freezes at zero degrees Celsius under standard atmospheric pressure.',
    'The train left the station before the morning fog had lifted.',
    'A prime number has exactly two positive divisors, one and itself.',
    'When sunlight reaches a leaf, chlorophyll absorbs some of its energy.'
]
prompt = 'The first step in baking bread is'
@torch.inference_mode()
def main():
    model = AutoModelForCausalLM.from_pretrained(directory, torch_dtype=torch.bfloat16,
                                                 attn_implementation='sdpa').eval()
    tok = AutoTokenizer.from_pretrained(directory)
    packed_weights = 0
    packed_bytes = 0
    borrow_stats = {}
    if mode != 'dense':
        if mode in ('borrow','compact'):
            from borrow import BorrowLinear
            kernels = Kernels(('borrow.cu',),('dot4','unpack4'), ('-DCOMPACT',) if mode == 'compact' else ())
        else:
            kernels = Kernels()
        for layer in model.model.layers:
            for name, linear in list(layer.named_modules()):
                if isinstance(linear, torch.nn.Linear) and (mode != 'selective' or name == 'mlp.down_proj'):
                    if mode in ('borrow','compact'):
                        packed = BorrowLinear(linear, kernels, compact=(mode == 'compact'))
                        for key,val in packed.stats.items():
                            borrow_stats[key] = borrow_stats.get(key,0) + val
                    else:
                        packed = PackedLinear(linear, kernels, 'vector_product' if mode in ('vector','selective') else 'product', dense_prefill=(mode == 'selective'))
                    layer.set_submodule(name, packed)
                    packed_weights += linear.weight.numel()
                    packed_bytes += sum(b.nbytes for b in packed.buffers())
    model.cuda()
    gc.collect()
    torch.cuda.empty_cache()
    if os.getenv('ZG_QUALITY') == '1':
        from quality import measure
        measure(model, tok, f'{directory}-{mode}-quality.json')
        return
    resident = torch.cuda.memory_allocated()
    report = dict(model=directory,mode=mode,device=torch.cuda.get_device_name(),
                  torch=torch.__version__,packed_weights=packed_weights,packed_bytes=packed_bytes,
                  borrow_stats=borrow_stats,resident_bytes=resident,prompt=prompt,tests=texts)
    ids = tok(prompt,return_tensors='pt').input_ids.cuda()
    steps = int(os.getenv('ZG_STEPS','24'))
    report['timed_steps'] = steps
    def run():
        prefill = model(ids,use_cache=True)
        token = prefill.logits[:,-1].argmax(-1,keepdim=True)
        cache = prefill.past_key_values
        generated = [token]
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(steps):
            result = model(token,past_key_values=cache,use_cache=True)
            cache = result.past_key_values
            token = result.logits[:,-1].argmax(-1,keepdim=True)
            generated.append(token)
        torch.cuda.synchronize()
        return steps/(time.perf_counter()-start),torch.cat(generated,dim=1)[0].tolist()
    run()
    torch.cuda.reset_peak_memory_stats()
    rates = []
    for _ in range(5):
        rate, tokens = run()
        rates.append(rate)
    report.update(decode_tokens_per_s=rates,median=statistics.median(rates),generated_ids=tokens,
                  completion=tok.decode(tokens),peak_decode_bytes=torch.cuda.max_memory_allocated())
    nll = 0
    targets = 0
    choices = []
    for text in texts:
        seq = tok(text,return_tensors='pt').input_ids.cuda()
        logits = model(seq,use_cache=False).logits[0,:-1].float()
        nll += torch.nn.functional.cross_entropy(logits,seq[0,1:],reduction='sum').item()
        targets += logits.shape[0]
        choices.extend(logits.argmax(-1).tolist())
    report.update(nll_nats=nll/targets,target_count=targets,teacher_forced_top1=choices)
    Path(f"{directory}-{mode}{os.getenv('ZG_TAG','')}.json").write_text(json.dumps(report,indent=2))
    print(report['median'],report['resident_bytes'],report['nll_nats'],flush=True)
main()



