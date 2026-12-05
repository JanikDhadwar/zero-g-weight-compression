"""A fixed-token comparison of the actual single-token path, plus 256-token prefill."""
import json, statistics, time
from pathlib import Path
import torch

passages = [
    "On Tuesday, Mira put three ice cubes into a glass and marked the water level. By lunch the cubes had melted. She wrote down what she saw before trying to explain it.",
    "A library has forty red books and twenty blue books. Six red books are borrowed. To find the number still on the shelf, subtract the borrowed books from the original total.",
    "The circuit worked on the bench but stopped when the lid was closed. A loose wire near the hinge was the first thing the technician checked.",
    "In a small town near the coast, the ferry left twice a day. People brought baskets of fruit in the morning and returned with letters in the evening.",
    "To calculate a running average, keep a sum and a count. Each new measurement changes both. Divide the updated sum by the updated count to get the new average.",
    "The telescope collected light for an hour. A passing cloud made one exposure dimmer, so the observers recorded the weather alongside their measurements."
]
@torch.inference_mode()
def measure(model, tok, output):
    scores, choices = [], []
    for text in passages:
        ids = tok(text,return_tensors='pt').input_ids.cuda()[0]
        cache = None
        for i in range(len(ids)-1):
            r = model(ids[i:i+1].reshape(1,1),past_key_values=cache,use_cache=True)
            cache = r.past_key_values
            logits = r.logits[0,-1].float()
            scores.append(-logits.log_softmax(0)[ids[i+1]].item())
            choices.append(logits.argmax().item())
    del cache, r, logits, ids
    ids = tok(' '.join(passages)*3,return_tensors='pt').input_ids[:,:256].cuda()
    assert ids.shape[1] == 256
    def prefill():
        torch.cuda.synchronize()
        start = time.perf_counter()
        model(ids,use_cache=True,logits_to_keep=1)
        torch.cuda.synchronize()
        return (time.perf_counter()-start)*1000
    prefill()
    torch.cuda.reset_peak_memory_stats()
    times = [prefill() for _ in range(7)]
    Path(output).write_text(json.dumps(dict(passages=passages,targets=len(scores),
        nll_nats=statistics.mean(scores),top1=choices,per_target_nll=scores,
        prefill_ms=times,median_prefill_ms=statistics.median(times),
        prefill_peak_bytes=torch.cuda.max_memory_allocated()),indent=2))


