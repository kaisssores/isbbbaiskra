import argparse, json, hashlib, random
from pathlib import Path
from collections import Counter
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from model import IskraGPT
from tokenizer import ByteBPE

ROOT = Path(__file__).resolve().parent

def extend_tokenizer(old, texts, target_vocab):
    seqs = [old.encode(t) for t in texts if t]
    merges = list(old.merges)
    while 256 + len(merges) + 2 < target_vocab:
        counts = Counter()
        for seq in seqs:
            counts.update(zip(seq, seq[1:]))
        if not counts:
            break
        n = max(counts.values())
        if n < 2:
            break
        pair = min(p for p, c in counts.items() if c == n)
        new_id = 256 + len(merges)
        out = []
        for seq in seqs:
            row, i = [], 0
            while i < len(seq):
                if i + 1 < len(seq) and (seq[i], seq[i + 1]) == pair:
                    row.append(new_id)
                    i += 2
                else:
                    row.append(seq[i])
                    i += 1
            out.append(row)
        seqs = out
        merges.append(pair)
    return ByteBPE(merges)

class Blocks(Dataset):
    def __init__(self, texts, tok, seq):
        self.rows = []
        for t in texts:
            ids = tok.encode(t) + [tok.eos_id]
            for i in range(0, max(1, len(ids) - 1), seq):
                z = ids[i:i + seq + 1]
                if len(z) >= 3:
                    self.rows.append(torch.tensor(z, dtype=torch.long))
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        return self.rows[i]

def collate(batch):
    n = max(map(len, batch))
    x = torch.full((len(batch), n - 1), 0, dtype=torch.long)
    y = torch.full((len(batch), n - 1), -100, dtype=torch.long)
    for i, z in enumerate(batch):
        x[i, :len(z) - 1] = z[:-1]
        y[i, :len(z) - 1] = z[1:]
    return x, y

def evaluate(model, loader, device):
    model.eval()
    loss_sum = tokens = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                                   ignore_index=-100, reduction='sum')
            loss_sum += loss.item()
            tokens += (y != -100).sum().item()
    return loss_sum / max(tokens, 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=300, help='optimizer steps in this chunk')
    ap.add_argument('--seq', type=int, default=64)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--vocab', type=int, default=768)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--resume', action='store_true', help='resume weights and optimizer from continued.pt')
    args = ap.parse_args()
    if args.steps < 1:
        raise ValueError('--steps must be positive')
    random.seed(41)
    torch.manual_seed(41)
    data, ck = ROOT / 'data', ROOT / 'checkpoints'
    ck.mkdir(exist_ok=True)
    oldtok = ByteBPE.load(ck / 'tokenizer.json')
    train_texts = [x.strip() for f in sorted((data / 'train').glob('*.txt'))
                   for x in f.read_text(encoding='utf-8').splitlines() if x.strip()]
    domain_path = ROOT.parent / 'training' / 'iskra_domain_clean.jsonl'
    domain = [json.loads(x)['text'] for x in domain_path.read_text(encoding='utf-8').splitlines() if x.strip()]
    train_texts += domain
    valid_texts = [x.strip() for f in sorted((data / 'validation').glob('*.txt'))
                   for x in f.read_text(encoding='utf-8').splitlines() if x.strip()]
    if not train_texts or not valid_texts:
        raise RuntimeError('missing train or validation corpus')
    tok = extend_tokenizer(oldtok, train_texts, args.vocab)
    tok.save(ck / 'tokenizer_extended.txt')
    model = IskraGPT(tok.vocab_size, width=256, heads=8, layers=6, ff=768, max_seq=args.seq)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=.01)
    start_step = 0
    history_path = ck / 'continued_history.json'
    history = json.loads(history_path.read_text(encoding='utf-8')) if args.resume and history_path.exists() else []
    if args.resume:
        saved = torch.load(ck / 'continued.pt', map_location='cpu', weights_only=False)
        if saved.get('tokenizer_sha256') != hashlib.sha256((ck / 'tokenizer_extended.txt').read_bytes()).hexdigest():
            raise RuntimeError('resume checkpoint tokenizer hash mismatch')
        model.load_state_dict(saved['model'])
        if 'optimizer' not in saved:
            raise RuntimeError('resume checkpoint has no optimizer state; refusing to reset optimizer')
        opt.load_state_dict(saved['optimizer'])
        start_step = int(saved.get('continued_steps', 0))
    else:
        old = torch.load(ck / 'best.pt', map_location='cpu', weights_only=False)
        state = old['model']
        old_n = state['tok.weight'].shape[0]
        if old_n != oldtok.vocab_size:
            raise RuntimeError('checkpoint/tokenizer vocabulary mismatch')
        old_eos, old_pad = oldtok.eos_id, oldtok.pad_id
        new_eos, new_pad = tok.eos_id, tok.pad_id
        model_state = model.state_dict()
        for k, v in state.items():
            if k in ('tok.weight', 'lm_head.weight'):
                model_state[k][:old_eos].copy_(v[:old_eos])
                model_state[k][new_eos].copy_(v[old_eos])
                model_state[k][new_pad].copy_(v[old_pad])
                for row in range(old_eos, model_state[k].shape[0]):
                    if row not in (new_eos, new_pad):
                        torch.nn.init.normal_(model_state[k][row:row + 1], mean=0, std=.02)
            elif k in model_state and model_state[k].shape == v.shape:
                model_state[k].copy_(v)
            elif k.startswith('pos.') and k in model_state:
                n = min(v.shape[0], model_state[k].shape[0])
                model_state[k][:n].copy_(v[:n])
            else:
                raise RuntimeError(f'cannot safely transfer parameter {k}: {tuple(v.shape)}')
        model.load_state_dict(model_state)
    model.to(args.device)
    opt_to_device = args.device
    for state in opt.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(opt_to_device)
    tr = DataLoader(Blocks(train_texts, tok, args.seq), batch_size=args.batch, shuffle=True, collate_fn=collate)
    va = DataLoader(Blocks(valid_texts, tok, args.seq), batch_size=args.batch, shuffle=False, collate_fn=collate)
    if not len(tr) or not len(va):
        raise RuntimeError('empty token blocks')
    iterator = iter(tr)
    model.train()
    total_steps = start_step + args.steps
    for local_step in range(1, args.steps + 1):
        try:
            x, y = next(iterator)
        except StopIteration:
            iterator = iter(tr)
            x, y = next(iterator)
        x, y = x.to(args.device), y.to(args.device)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
        if not torch.isfinite(loss):
            raise RuntimeError('non-finite loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if local_step % 100 == 0 or local_step == args.steps:
            global_step = start_step + local_step
            val = evaluate(model, va, args.device)
            row = {'step': global_step, 'train_loss': float(loss.item()), 'validation_loss': val}
            history.append(row)
            print(json.dumps(row), flush=True)
            model.train()
            torch.save({
                'model': model.state_dict(), 'optimizer': opt.state_dict(),
                'config': {'vocab_size': tok.vocab_size, 'max_seq': args.seq, 'width': 256,
                           'heads': 8, 'layers': 6, 'ff': 768},
                'continued_steps': global_step, 'validation_loss': val,
                'tokenizer_sha256': hashlib.sha256((ck / 'tokenizer_extended.txt').read_bytes()).hexdigest()
            }, ck / 'continued.pt')
            history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding='utf-8')
    report = {
        'continued_steps': total_steps, 'chunk_steps': args.steps,
        'old_vocab_size': oldtok.vocab_size, 'new_vocab_size': tok.vocab_size,
        'new_merges': len(tok.merges) - len(oldtok.merges),
        'train_examples': len(train_texts), 'validation_examples': len(valid_texts),
        'final_validation_loss': history[-1]['validation_loss'],
        'checkpoint': 'continued.pt',
        'note': 'Research-scale smoke corpus; not evidence of general assistant quality.'
    }
    (ck / 'continued_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False), flush=True)

if __name__ == '__main__':
    main()
