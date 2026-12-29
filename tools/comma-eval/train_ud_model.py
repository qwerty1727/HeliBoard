#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Train and evaluate the on-device Russian comma GRU on UD treebanks.

Downloads UD_Russian-Taiga and UD_Russian-GSD, trains on train splits,
selects thresholds on dev, and reports one untouched test split. The output
binary uses the exact RCM1 format consumed by CommaModel.java.
"""
from __future__ import annotations
import argparse, collections, json, math, os, random, re, struct, urllib.request
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BASE = "https://raw.githubusercontent.com/UniversalDependencies/{repo}/master/{file}"
IGNORED = set("«»\"'“”„()[]{}<>\x60´‘’")
LAGS = 3
MAGIC = 0x52434D31
SEED = 1727

def normalize(w: str) -> str:
    w = w.lower().replace("ё", "е").replace("\u0300", "").replace("\u0301", "")
    if any(c.isdigit() for c in w): return "<num>"
    if not any("а" <= c <= "я" for c in w): return "<lat>"
    x = w.replace("-", "")
    if (len(x) >= 4 and sum(c == "х" for c in x) >= 2 and
        all(c in "ахпыэ" for c in x)): return "хаха"
    if w.startswith("хе") or w.startswith("хи"): return "хаха"
    return w

def parse_conllu(path: Path):
    result, words, commas, others, pending_comma, pending_other = [], [], [], [], False, False
    def flush():
        nonlocal words, commas, others, pending_comma, pending_other
        if len(words) >= 2:
            result.append((words, commas, others))
        words, commas, others = [], [], []
        pending_comma = pending_other = False
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                flush(); continue
            if line.startswith("#"): continue
            cols = line.split("\t")
            if len(cols) < 10 or "-" in cols[0] or "." in cols[0]: continue
            form, upos = cols[1], cols[3]
            if upos == "PUNCT" or form in {",", ".", "!", "?", ":", ";", "—", "–", "…"}:
                if form == ",": pending_comma = True
                elif any(ch not in IGNORED for ch in form): pending_other = True
                continue
            if not any(ch.isalpha() or ch.isdigit() for ch in form): continue
            # Decimal commas are not sentence commas.
            decimal = (pending_comma and words and words[-1][-1:].isdigit()
                       and form[:1].isdigit())
            words.append(normalize(form))
            commas.append(bool(pending_comma and not decimal))
            others.append(bool(pending_other))
            pending_comma = pending_other = False
        flush()
    return result

def download_corpus(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    specs = {
      "train": [("UD_Russian-Taiga", f"ru_taiga-ud-train-{x}.conllu") for x in "abcde"] +
               [("UD_Russian-GSD", "ru_gsd-ud-train.conllu")],
      "dev": [("UD_Russian-Taiga", "ru_taiga-ud-dev.conllu"),
              ("UD_Russian-GSD", "ru_gsd-ud-dev.conllu")],
      "test": [("UD_Russian-Taiga", "ru_taiga-ud-test.conllu"),
               ("UD_Russian-GSD", "ru_gsd-ud-test.conllu")]
    }
    out = {}
    for split, files in specs.items():
        out[split] = []
        for repo, name in files:
            path = root / name
            if not path.exists():
                url = BASE.format(repo=repo, file=name)
                print("download", url, flush=True)
                urllib.request.urlretrieve(url, path)
            out[split].extend(parse_conllu(path))
        print(split, "sentences", len(out[split]), flush=True)
    return out

def vocabularies(train):
    wc, s3c, s4c = collections.Counter(), collections.Counter(), collections.Counter()
    for words, _, _ in train:
        for w in words:
            wc[w] += 1
            s3c[w[-3:]] += 1
            s4c[w[-4:]] += 1
    words = ["<unk>", "<eos>"] + [w for w,_ in wc.most_common(49998) if w not in {"<unk>","<eos>"}]
    s3 = ["<unk>", "<eos>"] + [w for w,_ in s3c.most_common(3998) if w not in {"<unk>","<eos>"}]
    s4 = ["<unk>", "<eos>"] + [w for w,_ in s4c.most_common(8998) if w not in {"<unk>","<eos>"}]
    return words, s3, s4

class CommaNet(nn.Module):
    def __init__(self, nv, n3, n4, dw=56, ds=24, hidden=512, mlp=512):
        super().__init__()
        self.dw,self.ds,self.hidden,self.mlp=dw,ds,hidden,mlp
        self.word=nn.Embedding(nv,dw); self.s3=nn.Embedding(n3,ds); self.s4=nn.Embedding(n4,ds)
        inp=dw+2*ds+3
        self.gate=nn.Linear(inp+hidden,2*hidden)
        self.state=nn.Linear(inp+hidden,hidden)
        self.mlp_layer=nn.Linear(hidden+3*inp,mlp)
        self.out=nn.Linear(mlp,3)
    def forward(self, wi, i3, i4, comma, other, first, valid):
        x=torch.cat([self.word(wi),self.s3(i3),self.s4(i4),
                     comma.unsqueeze(-1),other.unsqueeze(-1),first.unsqueeze(-1)],-1)
        b,t,_=x.shape; h=x.new_zeros((b,self.hidden)); outputs=[]
        for k in range(t):
            live=valid[:,k].unsqueeze(-1)
            joined=torch.cat([x[:,k],h],-1)
            gates=torch.sigmoid(self.gate(joined))
            z,r=gates.chunk(2,-1)
            candidate=torch.tanh(self.state(torch.cat([x[:,k],r*h],-1)))
            hn=h+z*(candidate-h)
            h=torch.where(live,hn,h)
            parts=[h,x[:,k]]
            for lag in (1,2):
                parts.append(x[:,k-lag] if k>=lag else torch.zeros_like(x[:,k]))
            outputs.append(self.out(F.relu(self.mlp_layer(torch.cat(parts,-1)))))
        return torch.stack(outputs,1)

def encode(data, maps, max_words=64, use_gold_context=True):
    wm,m3,m4=maps; rows=[]
    for words, commas, others in data:
        if len(words)>max_words: continue
        n=len(words); wids=[wm.get(w,0) for w in words]+[1]
        s3=[m3.get(w[-3:],0) for w in words]+[1]
        s4=[m4.get(w[-4:],0) for w in words]+[1]
        c=list(commas)+[False]; o=list(others)+[False]; first=[i==0 for i in range(n)]+[False]
        c3=[bool(i>=3 and c[i-3]) for i in range(n+1)]
        labels=[[0.0]*3 for _ in range(n+1)]; mask=[[False]*3 for _ in range(n+1)]
        for t in range(n+1):
            for lag in range(3):
                g=t-lag
                if 1<=g<n:
                    labels[t][lag]=float(c[g]); mask[t][lag]=True
        rows.append((wids,s3,s4,c3,o,first,labels,mask,n,c))
    return rows

def batches(rows, batch_size, shuffle):
    ids=list(range(len(rows)))
    if shuffle: random.shuffle(ids)
    # Bucket only shuffled training batches; evaluation preserves row order.
    if shuffle: ids.sort(key=lambda i: len(rows[i][0])//8)
    chunks=[ids[i:i+batch_size] for i in range(0,len(ids),batch_size)]
    if shuffle: random.shuffle(chunks)
    for chunk in chunks:
        rs=[rows[i] for i in chunk]; t=max(len(r[0]) for r in rs); b=len(rs)
        def pad(col, fill=0, dtype=torch.long):
            a=torch.full((b,t),fill,dtype=dtype)
            for j,r in enumerate(rs): a[j,:len(r[col])]=torch.tensor(r[col],dtype=dtype)
            return a
        wi=pad(0); i3=pad(1); i4=pad(2); c=pad(3,dtype=torch.float32)
        o=pad(4,dtype=torch.float32); first=pad(5,dtype=torch.float32)
        valid=torch.zeros((b,t),dtype=torch.bool)
        for j,r in enumerate(rs): valid[j,:len(r[0])]=True
        y=torch.zeros((b,t,3)); mask=torch.zeros((b,t,3),dtype=torch.bool)
        for j,r in enumerate(rs):
            n=len(r[0]); y[j,:n]=torch.tensor(r[6]); mask[j,:n]=torch.tensor(r[7])
        yield wi,i3,i4,c,o,first,valid,y,mask

def metric(prob, rows, thresholds):
    tp=fp=fn=tn=exact=0
    for p,r in zip(prob,rows):
        n=r[8]; ok=True
        for g in range(1,n):
            got=any(p[g+lag,lag]>=thresholds[lag] for lag in range(3) if g+lag<=n)
            want=bool(r[3][g-3]) if False else bool(r[6][g][0])
            # Labels are stored at t=g, lag=0.
            if want and got: tp+=1
            elif got: fp+=1; ok=False
            elif want: fn+=1; ok=False
            else: tn+=1
        exact+=int(ok)
    pr=tp/max(1,tp+fp); rc=tp/max(1,tp+fn)
    f07=1.49*pr*rc/max(1e-12,.49*pr+rc)
    return {"precision":pr,"recall":rc,"f1":2*pr*rc/max(1e-12,pr+rc),
            "f0.7":f07,"exact":exact,"sentences":len(rows),"tp":tp,"fp":fp,"fn":fn,"tn":tn}

@torch.no_grad()
def online_predict_one(net, row, thresholds, device):
    """Single-pass simulation of the production rolling GRU and comma feedback."""
    wi,i3,i4,gold_comma3,other,first,_,_,n,gold_commas=row
    inserted=[False]*n
    predicted=[False]*n
    xs=[]; probs=[]
    h=torch.zeros((1,net.hidden),dtype=torch.float32,device=device)

    def step(t, eos=False, check=True):
        nonlocal h
        word_id=1 if eos else wi[t]
        s3_id=1 if eos else i3[t]
        s4_id=1 if eos else i4[t]
        comma3=bool(gold_comma3[t] or (t>=3 and inserted[t-3]))
        o=False if eos else bool(other[t])
        is_first=(t==0)
        ids=lambda v: torch.tensor([v],dtype=torch.long,device=device)
        x=torch.cat([
            net.word(ids(word_id)),net.s3(ids(s3_id)),net.s4(ids(s4_id)),
            torch.tensor([[float(comma3),float(o),float(is_first)]],device=device)
        ],dim=-1)
        joined=torch.cat([x,h],dim=-1)
        z,r=torch.sigmoid(net.gate(joined)).chunk(2,dim=-1)
        candidate=torch.tanh(net.state(torch.cat([x,r*h],dim=-1)))
        h=h+z*(candidate-h)
        zero=torch.zeros_like(x)
        features=torch.cat([h,x,xs[-1] if xs else zero,
                            xs[-2] if len(xs)>1 else zero],dim=-1)
        p=torch.sigmoid(net.out(F.relu(net.mlp_layer(features))))[0].cpu().numpy()
        xs.append(x); probs.append(p)

        # Production checks only gaps in the newest three prediction rows.
        if check and t>=1:
            for gap in range(max(1,t-2),min(t,n-1)+1):
                if inserted[gap] or other[gap]:
                    continue
                for lag in range(3):
                    row_index=gap+lag
                    if row_index<=t and row_index>=t-2:
                        if probs[row_index][lag]>thresholds[lag]:
                            predicted[gap]=True
                            # Existing gold punctuation is context, not a new insertion.
                            if not gold_commas[gap]:
                                inserted[gap]=True
                            break

    # Each non-final word is processed when its following space arrives.
    # At sentence end, process the final word and EOS in one call; do not
    # create a fictitious space-triggered prediction for the final word.
    for t in range(n-1):
        step(t,False)
    step(n-1,False,check=False)
    # The EOS step adds the final context row and is the only final prediction.
    step(n,True,check=True)
    return predicted

@torch.no_grad()
def online_predict(net, rows, thresholds, device):
    net.eval()
    return [online_predict_one(net,r,thresholds,device) for r in rows]

def metric(predictions, rows):
    tp=fp=fn=tn=exact=0
    for pred,r in zip(predictions,rows):
        n=r[8]; ok=True
        for g in range(1,n):
            want=bool(r[6][g][0]); got=bool(pred[g])
            if want and got: tp+=1
            elif got: fp+=1; ok=False
            elif want: fn+=1; ok=False
            else: tn+=1
        exact+=int(ok)
    pr=tp/max(1,tp+fp); rc=tp/max(1,tp+fn)
    f07=1.49*pr*rc/max(1e-12,.49*pr+rc)
    return {"precision":pr,"recall":rc,"f1":2*pr*rc/max(1e-12,pr+rc),
            "f0.7":f07,"exact":exact,"sentences":len(rows),"tp":tp,"fp":fp,"fn":fn,"tn":tn}

def tune(net, rows, start, device):
    th=list(start)
    # Small coordinate search: tune only on dev, using the actual online insertion loop.
    for _ in range(2):
        for lag in range(3):
            best=(-1,None)
            for value in (0.55,0.65,0.75,0.80,0.85,0.90,0.93,0.96):
                trial=th.copy(); trial[lag]=value
                score=metric(online_predict(net,rows,trial,device),rows)["f0.7"]
                if score>best[0]: best=(score,value)
            th[lag]=best[1]
    return th

def save_asset(path, net, vocabs, thresholds):
    def i(v): return struct.pack(">i",int(v))
    def f(v): return struct.pack(">f",float(v))
    def vocab(v):
        blob="\n".join(v).encode("utf-8")
        return i(len(v))+i(len(blob))+blob
    def matrix(a):
        a=a.detach().cpu().float().numpy()
        rows,cols=a.shape; out=bytearray(i(rows)+i(cols))
        q=np.empty((rows,cols),dtype=np.int8)
        for r in range(rows):
            scale=max(float(np.max(np.abs(a[r])))/127.0,1e-12)
            out.extend(f(scale))
            q[r]=np.clip(np.rint(a[r]/scale),-127,127).astype(np.int8)
        out.extend(q.tobytes())
        return out
    def bias(a): return b"".join(f(x) for x in a.detach().cpu().numpy())
    dw,ds,h,m=net.dw,net.ds,net.hidden,net.mlp
    inp=dw+2*ds+3
    out=bytearray(i(MAGIC)+i(dw)+i(ds)+i(h)+i(m)+i(LAGS))
    for x in thresholds: out.extend(f(x))
    for v in vocabs: out.extend(vocab(v))
    out.extend(matrix(net.word.weight)); out.extend(matrix(net.s3.weight)); out.extend(matrix(net.s4.weight))
    out.extend(matrix(net.gate.weight)); out.extend(bias(net.gate.bias))
    out.extend(matrix(net.state.weight)); out.extend(bias(net.state.bias))
    out.extend(matrix(net.mlp_layer.weight)); out.extend(bias(net.mlp_layer.bias))
    out.extend(matrix(net.out.weight)); out.extend(bias(net.out.bias))
    path.write_bytes(out)

def load_asset(path, device):
    data=memoryview(path.read_bytes()); off=0
    def ri():
        nonlocal off; v=struct.unpack_from(">i",data,off)[0]; off+=4; return v
    def rf():
        nonlocal off; v=struct.unpack_from(">f",data,off)[0]; off+=4; return v
    magic=ri()
    if magic!=MAGIC: raise ValueError("baseline is not RCM1")
    dw,ds,h,m,lags=ri(),ri(),ri(),ri(),ri()
    th=[rf() for _ in range(lags)]
    voc=[]
    for _ in range(3):
        count,n=ri(),ri(); voc.append(bytes(data[off:off+n]).decode("utf-8").split("\n")); off+=n
        assert len(voc[-1])==count
    net=CommaNet(len(voc[0]),len(voc[1]),len(voc[2]),dw,ds,h,m).to(device)
    def matrix(layer):
        nonlocal off
        rows,cols=ri(),ri()
        scales=[rf() for _ in range(rows)]
        q=np.frombuffer(data[off:off+rows*cols],dtype=np.int8).copy().reshape(rows,cols); off+=rows*cols
        a=q.astype(np.float32)*np.asarray(scales,dtype=np.float32)[:,None]
        layer.weight.data.copy_(torch.from_numpy(a).to(device))
    def bias(layer):
        nonlocal off
        a=np.array([rf() for _ in range(layer.bias.numel())],dtype=np.float32)
        layer.bias.data.copy_(torch.from_numpy(a).to(device))
    matrix(net.word); matrix(net.s3); matrix(net.s4); matrix(net.gate); bias(net.gate)
    matrix(net.state); bias(net.state); matrix(net.mlp_layer); bias(net.mlp_layer)
    matrix(net.out); bias(net.out)
    if off!=len(data): raise ValueError("trailing bytes in baseline")
    return net,voc,th

def transfer_from_baseline(candidate, candidate_vocab, baseline, baseline_vocab):
    """Warm-start matching tokens and all shape-compatible recurrent layers."""
    for dst, src, dv, sv in (
        (candidate.word, baseline.word, candidate_vocab[0], baseline_vocab[0]),
        (candidate.s3, baseline.s3, candidate_vocab[1], baseline_vocab[1]),
        (candidate.s4, baseline.s4, candidate_vocab[2], baseline_vocab[2]),
    ):
        src_ids={token:i for i,token in enumerate(sv)}
        with torch.no_grad():
            for i,token in enumerate(dv):
                j=src_ids.get(token)
                if j is not None: dst.weight[i].copy_(src.weight[j])
    with torch.no_grad():
        for dst,src in ((candidate.gate,baseline.gate),(candidate.state,baseline.state),
                        (candidate.mlp_layer,baseline.mlp_layer),(candidate.out,baseline.out)):
            if dst.weight.shape != src.weight.shape or dst.bias.shape != src.bias.shape:
                raise ValueError("baseline dense-layer shape mismatch")
            dst.weight.copy_(src.weight); dst.bias.copy_(src.bias)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,default=Path("build/ud"))
    ap.add_argument("--baseline",type=Path,default=Path("app/src/main/assets/ru_commas.bin"))
    ap.add_argument("--out",type=Path,default=Path("build/candidate"))
    ap.add_argument("--epochs",type=int,default=3); ap.add_argument("--batch-size",type=int,default=16)
    ap.add_argument("--threads",type=int,default=2); ap.add_argument("--max-words",type=int,default=64)
    ap.add_argument("--max-train-sentences",type=int,default=40000)
    ap.add_argument("--max-dev-sentences",type=int,default=500)
    args=ap.parse_args()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)
    device=torch.device("cpu")
    corpus=download_corpus(args.data)
    train_raw=corpus["train"]; dev_raw=corpus["dev"]; test_raw=corpus["test"]
    if args.max_dev_sentences and len(dev_raw)>args.max_dev_sentences:
        random.shuffle(dev_raw); dev_raw=dev_raw[:args.max_dev_sentences]
    if args.max_train_sentences and len(train_raw)>args.max_train_sentences:
        random.shuffle(train_raw); train_raw=train_raw[:args.max_train_sentences]
    vocabs=vocabularies(train_raw); maps=tuple({w:i for i,w in enumerate(v)} for v in vocabs)
    train=encode(train_raw,maps,args.max_words,use_gold_context=True); dev=encode(dev_raw,maps,args.max_words,use_gold_context=False); test=encode(test_raw,maps,args.max_words,use_gold_context=False)
    print("encoded",{"train":len(train),"dev":len(dev),"test":len(test),
                     "vocab":[len(v) for v in vocabs]},flush=True)
    base,base_vocab,base_th=load_asset(args.baseline,device)
    net=CommaNet(*(len(v) for v in vocabs)).to(device)
    transfer_from_baseline(net,vocabs,base,base_vocab)
    print("initialized from baseline; matched vocabulary tokens",
          [sum(w in set(base_vocab[k]) for w in vocabs[k]) for k in range(3)],flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=1e-4,weight_decay=1e-5)
    for ep in range(args.epochs):
        net.train(); loss_sum=0.; steps=0
        for batch in batches(train,args.batch_size,True):
            wi,i3,i4,c,o,first,valid,y,mask=batch
            opt.zero_grad(set_to_none=True)
            logits=net(wi,i3,i4,c,o,first,valid)
            loss=F.binary_cross_entropy_with_logits(logits[mask],y[mask])
            loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
            opt.step(); loss_sum+=float(loss); steps+=1
        print("epoch",ep+1,"loss",round(loss_sum/max(1,steps),5),flush=True)
    thresholds=tune(net,dev,[.93,.80,.75],device)
    dev_predictions=online_predict(net,dev,thresholds,device)
    print("candidate dev",json.dumps(metric(dev_predictions,dev)),"thresholds",thresholds,flush=True)
    # Baseline uses its own vocabulary and thresholds tuned on the same dev split.
    base_maps=tuple({w:i for i,w in enumerate(v)} for v in base_vocab)
    base_dev=encode(dev_raw,base_maps,args.max_words,use_gold_context=False)
    base_test=encode(test_raw,base_maps,args.max_words,use_gold_context=False)
    base_thresholds=tune(base,base_dev,base_th,device)
    base_dev_predictions=online_predict(base,base_dev,base_thresholds,device)
    base_test_predictions=online_predict(base,base_test,base_thresholds,device)
    candidate_test_predictions=online_predict(net,test,thresholds,device)
    print("baseline dev",json.dumps(metric(base_dev_predictions,base_dev)),flush=True)
    print("baseline test",json.dumps(metric(base_test_predictions,base_test)),flush=True)
    print("candidate test",json.dumps(metric(candidate_test_predictions,test)),flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    save_asset(args.out/"ru_commas_candidate.bin",net,vocabs,thresholds)
    report={"seed":SEED,"epochs":args.epochs,"thresholds":thresholds,
            "vocab_sizes":[len(v) for v in vocabs],
            "baseline_dev":metric(base_dev_predictions,base_dev),
            "baseline_test":metric(base_test_predictions,base_test),
            "baseline_thresholds":base_thresholds,
            "candidate_dev":metric(dev_predictions,dev),
            "candidate_test":metric(candidate_test_predictions,test)}
    (args.out/"metrics.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("candidate saved",args.out/"ru_commas_candidate.bin",flush=True)

if __name__=="__main__": main()
