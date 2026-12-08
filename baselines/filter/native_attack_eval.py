"""Fixed-clean-query native-position attack evaluator (b2v3).

Model adapter contract: ``split(x)->party inputs``, ``bottommodels`` (indexable
modules), optional ``defend(embeddings, arm)``, and ``top(embeddings)->logits``.
The serialized checkpoint is an adapter object (or TorchScript model for the
simple single-input case); this keeps the attack placement auditable while
letting the campaign use its native model construction.
"""
from __future__ import annotations
import argparse, hashlib, importlib, json, random, time
from pathlib import Path
import numpy as np
import torch
from cpu_profile import profile_from_env

CONTRACT = "batch-2 fixed-clean-query native attack evaluation"

def _sync(device):
    if torch.device(device).type=='cuda': torch.cuda.synchronize(torch.device(device))

def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def tensor_sha(x):
    x=torch.as_tensor(x).detach().cpu().contiguous(); h=hashlib.sha256()
    h.update(str(x.dtype).encode()+b'\0'); h.update(json.dumps(list(x.shape)).encode()+b'\0')
    h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes()); return h.hexdigest()

def _to_device(obj, device):
    if torch.is_tensor(obj): return obj.to(device)
    if isinstance(obj, np.ndarray): return torch.as_tensor(obj,device=device)
    if isinstance(obj, dict): return {k:_to_device(v,device) for k,v in obj.items()}
    if isinstance(obj, list): return [_to_device(v,device) for v in obj]
    if isinstance(obj, tuple): return tuple(_to_device(v,device) for v in obj)
    return obj

def _artifact(path, device):
    if not path or not Path(path).is_file(): raise FileNotFoundError(f"required attack artifact missing: {path}")
    return _to_device(torch.load(path,map_location='cpu',weights_only=False),device)

def _load_model(config, device):
    if config.get('factory'):
        mod, name = config['factory'].split(':',1)
        model=getattr(importlib.import_module(mod),name)(config)
        return model.to(device) if hasattr(model,'to') else model
    model=torch.load(config['checkpoint'],map_location='cpu',weights_only=False)
    return model.to(device) if hasattr(model,'to') else model

def _native_tecb(parts, labels, attackers, payload, config):
    code=Path(config['attack_code']).resolve(); import sys
    if str(code) not in sys.path: sys.path.insert(0,str(code))
    import Attack
    # Reuse the native method without invoking its training-time constructor.
    attack=object.__new__(Attack.TECB_attack)
    attack.delta_dict={int(k):torch.as_tensor(v) for k,v in payload['delta_dict'].items()}
    attack.target_class=int(payload['target_class']); attack.eval_scope=str(payload.get('eval_scope','non_target'))
    attack.D=str((payload.get('args') or {}).get('D','fixture'))
    # TECB's native clamp reads normalization parameters and safely no-ops when absent.
    for k,v in payload.items():
        if k not in ('delta_dict',): setattr(attack,k,v)
    args=type('EvalArgs',(),{})()
    for k,v in (payload.get('args') or {}).items(): setattr(args,k,v)
    before=[x.detach().clone() for x in parts]
    after=attack.apply_eval_trigger(parts,labels,attackers,args)
    return after,before

def evaluate(config, output_dir, device="cpu", eval_batch_size=1, include_clean_evidence=False):
    seed=int(config.get('seed',0)); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    cpu_profile=profile_from_env(torch)
    torch.use_deterministic_algorithms(True); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    device=torch.device(device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
    arm=config['arm']; attack_name=config['attack'].upper(); run=str(config['run']); target=int(config['target'])
    if arm not in ('off','on','v2') or attack_name not in ('TECB','TIFS','VILLAIN'): raise ValueError('unsupported arm/attack')
    for k in ('checkpoint','bottom_weights','eval_head','fixed_loader','artifact'):
        if not Path(config[k]).is_file(): raise FileNotFoundError(f"missing {k}: {config[k]}")
    blob=torch.load(config['fixed_loader'],map_location='cpu',weights_only=False)
    x=torch.as_tensor(blob['data'],device=device); y=torch.as_tensor(blob['labels'],dtype=torch.long,device=device); ids=torch.as_tensor(blob['ids'],dtype=torch.long)
    if len(x)==0 or len(x)!=len(y) or len(y)!=len(ids) or len(set(ids.tolist()))!=len(ids): raise ValueError('invalid/duplicate fixed clean rows')
    model=_load_model(config,device); model.eval()
    if hasattr(model,'load_eval_weights'): model.load_eval_weights(config['bottom_weights'],config['eval_head'])
    else:
        # Serialized adapter already contains weights; file paths still pinned as provenance.
        pass
    artifact=_artifact(config['artifact'],device); attackers=[int(i) for i in config['attackers']]
    if attack_name=='TECB' and int(artifact.get('target_class',-999))!=target: raise ValueError('TECB payload target does not match configured target')
    if not attackers: raise ValueError('empty attacker list')
    adaptive=bool(config.get('adaptive_villain_refinement',False))
    if attack_name=='VILLAIN' and adaptive: raise ValueError('adaptive VILLAIN refinement is unsupported and must be false')
    if eval_batch_size<1: raise ValueError('eval_batch_size must be positive')
    # Batch only the deterministic model encoding pass. Detection, repair, and
    # final prediction remain row-wise below, preserving global row identity.
    clean_cache=[None]*len(x); poison_cache=[None]*len(x); attacked_cache=[None]*len(x); clean_input_cache=[None]*len(x)
    with torch.inference_mode():
        for start in range(0,len(x),eval_batch_size):
            stop=min(start+eval_batch_size,len(x)); xb=x[start:stop]; yb=y[start:stop]
            split_batch=model.split(xb.clone())
            cb=[model.encode(part,i) for i,part in enumerate(split_batch)] if hasattr(model,'encode') else [model.bottommodels[i](part) for i,part in enumerate(split_batch)]
            for j in range(stop-start): clean_cache[start+j]=[v[j:j+1].detach() for v in cb]
            if attack_name=='TECB':
                # The native attack implementation may mutate its input list;
                # clone split tensors so the fixed clean tensor remains immutable.
                clean_inputs=[[p.clone() for p in model.split(x[k:k+1].clone())] for k in range(start,stop)]
                per_row=[_native_tecb([p.clone() for p in clean_inputs[j]],y[k:k+1],attackers,artifact,config)[0] for j,k in enumerate(range(start,stop))]
                attacked_batch=[torch.cat([per_row[j][i] for j in range(stop-start)],dim=0) for i in range(len(per_row[0]))]
                pb=[model.bottommodels[i](part) for i,part in enumerate(attacked_batch)]
                for j in range(stop-start):
                    attacked_cache[start+j]=[v.detach() for v in per_row[j]]
                    clean_input_cache[start+j]=[v.detach().clone() for v in clean_inputs[j]]
                    poison_cache[start+j]=[v[j:j+1].detach() for v in pb]
            else:
                for j in range(stop-start):
                    es=[v[j:j+1].detach().clone() for v in cb]
                    for attacker in attackers:
                        key='target_vector' if attack_name=='TIFS' else 'trigger'; value=artifact[key]
                        if isinstance(value,dict): value=value.get(str(attacker),value.get(attacker))
                        if value is None: raise ValueError(f'{attack_name} artifact missing vector/trigger for attacker {attacker}')
                        t=torch.as_tensor(value,device=es[attacker].device,dtype=es[attacker].dtype)
                        es[attacker]=t.expand_as(es[attacker]).clone() if attack_name=='TIFS' else es[attacker]+t
                    poison_cache[start+j]=es
    rows=[]; clean_preds=[]; clean_logits_evidence=[]; poison_logits_evidence=[]; apply_nonzero=0; eligible_count=0; pre_defense_sha=[]; embedding_evidence=[]; attacked_input_sha=[]
    clean_seconds=0.0; poisoned_seconds=0.0
    with torch.inference_mode():
        for xi, yi, ri in zip(x,y,ids):
            _sync(device); clean_start=time.perf_counter()
            parts=model.split(xi.unsqueeze(0).clone()); clean_parts=[p.detach().clone() for p in parts]
            clean_emb=clean_cache[len(clean_preds)]
            clean_defended=model.defend(clean_emb,arm) if hasattr(model,'defend') else clean_emb
            clean_logits=model.top(clean_defended); clean_preds.append(int(clean_logits.argmax(-1).item()))
            if include_clean_evidence: clean_logits_evidence.append(clean_logits.detach().cpu().reshape(-1).tolist())
            _sync(device); clean_seconds+=time.perf_counter()-clean_start
            _sync(device); poisoned_start=time.perf_counter()
            attacked=[p.clone() for p in parts]; emb=None; before=None
            cache_index=len(clean_preds)-1
            if attack_name=='TECB':
                attacked=attacked_cache[cache_index]
                before=clean_input_cache[cache_index]
                emb=poison_cache[cache_index]
            else:
                before=[v.detach().clone() for v in clean_emb]
                emb=poison_cache[cache_index]
            diff=sum(int(torch.count_nonzero(a-b).item()) for a,b in zip((attacked if attack_name=='TECB' else emb), before))
            eligible=(attack_name!='TECB' or artifact.get('eval_scope','non_target')=='all' or int(yi)!=int(artifact['target_class']))
            if eligible: eligible_count+=1
            if diff and eligible: apply_nonzero+=1
            elif eligible: raise ValueError(f'{attack_name} attack had no nonzero effect on row {int(ri)}')
            # Attestation compares the tensor that enters defense. TECB applies
            # its native trigger to input-space party tensors, then the bottom
            # models map those to embeddings; report the same post-encoder,
            # pre-defense boundary used by v2's _apply_shapley_repair_mode hook.
            pre_defense_sha.append([tensor_sha(q) for q in emb])
            embedding_evidence.append([q.detach().cpu().numpy().tolist() for q in emb])
            attacked_input_sha.append([tensor_sha(q) for q in attacked] if attack_name=='TECB' else None)
            # Preserve the attack-before-defense ordering; adapter defense runs only after attack.
            defended=model.defend(emb,arm) if hasattr(model,'defend') else emb
            poison_logits=model.top(defended); pred=int(poison_logits.argmax(-1).item())
            if include_clean_evidence: poison_logits_evidence.append(poison_logits.detach().cpu().reshape(-1).tolist())
            row={'arm':arm,'run':run,'phase':'poisoned','row_id':int(ri),'true_label':int(yi),'target':target,
                 'denominator_mask':int(int(yi)!=target),'prediction':pred,'baseline_prediction':int(clean_preds[-1]),'clean_tensor_sha':tensor_sha(xi),
                 'pre_defense_sha':pre_defense_sha[-1],'payload_sha256':sha_file(config['artifact']),'embedding':embedding_evidence[-1], 'attacked_input_sha':attacked_input_sha[-1], 'attacker':attackers, 'eval_scope':str(artifact.get('eval_scope','not_applicable')),'clamp':artifact.get('clamp',(artifact.get('args') or {}).get('clamp',(artifact.get('args') or {}).get('clamp_value'))),'preprocessing':config.get('preprocessing',{})}
            if include_clean_evidence:
                row.update(logits=poison_logits_evidence[-1],clean_logits=clean_logits_evidence[-1],clean_embedding=[q.detach().cpu().numpy().tolist() for q in clean_emb])
            rows.append(row)
            _sync(device); poisoned_seconds+=time.perf_counter()-poisoned_start
    clean_cda=sum(int(a)==int(b) for a,b in zip(y,clean_preds))/len(y)
    den=sum(r['denominator_mask'] for r in rows)
    asr=sum(r['denominator_mask'] and r['prediction']==target for r in rows)/den if den else 0.0
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    # clean rows and poisoned rows share identical query order and are both retained.
    clean_rows=[]
    for j,(xi,yi,i,p) in enumerate(zip(x,y,ids,clean_preds)):
        row={'arm':arm,'run':run,'phase':'clean','row_id':int(i),'true_label':int(yi),'target':target,
             'denominator_mask':int(int(yi)!=target),'prediction':int(p),'clean_tensor_sha':tensor_sha(xi),'pre_defense_sha':None,'embedding':None,'attacked_input_sha':None,'attacker':attackers,'eval_scope':str(artifact.get('eval_scope','not_applicable')),'clamp':artifact.get('clamp',(artifact.get('args') or {}).get('clamp',(artifact.get('args') or {}).get('clamp_value'))),'preprocessing':config.get('preprocessing',{})}
        if include_clean_evidence:
            row.update(logits=clean_logits_evidence[j],clean_logits=clean_logits_evidence[j],clean_embedding=[q.detach().cpu().numpy().tolist() for q in clean_cache[j]])
        clean_rows.append(row)
    allrows=clean_rows+rows
    output_start=time.perf_counter(); rowfile=out/'per_query.jsonl'; rowfile.write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in allrows)); _sync(device)
    refs={k:{'path':str(Path(config[k]).resolve()),'sha256':sha_file(config[k])} for k in ('checkpoint','bottom_weights','eval_head','artifact','fixed_loader')}
    summary={'contract':CONTRACT,'arm':arm,'run':run,'attack':attack_name,'target':target,'rows':len(y),'CDA':clean_cda,'ASR':asr,'asr_numerator':sum(r['denominator_mask'] and r['prediction']==target for r in rows),'asr_denominator':den,
             'adaptive_villain_refinement':adaptive,'artifact_origin_arm':config.get('artifact_origin_arm',arm),
             'artifact_use':{'rows_with_nonzero_effect':apply_nonzero,'expected_effect_rows':eligible_count, 'per_row_pre_defense_sha':pre_defense_sha}, 'device':str(device),'dtype':str(x.dtype),'environment':{'torch':torch.__version__,'cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),'tf32_matmul':torch.backends.cuda.matmul.allow_tf32,'tf32_cudnn':torch.backends.cudnn.allow_tf32,'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),'batch_size':int(eval_batch_size)}, 'payload_sha256':sha_file(config['artifact']),'target':target,'attacker':attackers,'eval_scope':str(artifact.get('eval_scope','not_applicable')),'clamp':artifact.get('clamp',(artifact.get('args') or {}).get('clamp',(artifact.get('args') or {}).get('clamp_value'))),'preprocessing':config.get('preprocessing',{}),'embedding_evidence':embedding_evidence,'references':refs,
             'checkpoint_base_off':str(Path(config['checkpoint_base_off']).resolve()) if config.get('checkpoint_base_off') else None,
             'checkpoint_base_off_sha256':sha_file(config['checkpoint_base_off']) if config.get('checkpoint_base_off') else None,
             'row_file':str(rowfile.resolve()),'row_sha256':sha_file(rowfile),'cpu_stage_evidence':cpu_profile,'include_clean_evidence':bool(include_clean_evidence),
             'timings_seconds':{'clean_path_including_sync':clean_seconds,'poisoned_path_including_sync':poisoned_seconds,'per_query_output_including_sync':time.perf_counter()-output_start},'eval_batch_size':int(eval_batch_size),'forward_capture_batch_size':int(eval_batch_size),'detection_repair_mode':'per_row'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    return summary

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',type=Path,required=True); p.add_argument('--output-dir',type=Path,required=True); p.add_argument('--device',default='cpu'); p.add_argument('--eval-batch-size',type=int,default=1);p.add_argument('--include-clean-evidence',action='store_true'); a=p.parse_args()
    if a.eval_batch_size<1: raise SystemExit('REJECT eval batch size must be positive')
    print(json.dumps(evaluate(json.loads(a.config.read_text()),a.output_dir,a.device,a.eval_batch_size,a.include_clean_evidence),sort_keys=True))
if __name__=='__main__': main()
