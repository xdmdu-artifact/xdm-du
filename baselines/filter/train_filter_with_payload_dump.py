"""Capture each native poison-eval endpoint and publish the arm's matching one."""
from __future__ import annotations
import hashlib, json, runpy, sys
from pathlib import Path
import torch
import numpy as np

ARTIFACT_ROOT=Path(__file__).resolve().parents[2]
CODE=ARTIFACT_ROOT/"code"
FILTER_DIR=Path(__file__).resolve().parent
for entry in (str(FILTER_DIR),str(CODE)):
    if entry not in sys.path: sys.path.insert(0,entry)

def cpu_tree(x):
    if torch.is_tensor(x): return x.detach().cpu().clone()
    if isinstance(x,dict): return {k:cpu_tree(v) for k,v in x.items()}
    if isinstance(x,list): return [cpu_tree(v) for v in x]
    if isinstance(x,tuple): return tuple(cpu_tree(v) for v in x)
    return x

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def equal_tree(a,b):
    if torch.is_tensor(a) or torch.is_tensor(b):
        return torch.equal(torch.as_tensor(a).cpu(),torch.as_tensor(b).cpu())
    if isinstance(a,np.ndarray) or isinstance(b,np.ndarray):
        return np.array_equal(np.asarray(a),np.asarray(b))
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(equal_tree(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)) and isinstance(b,(tuple,list)):
        return len(a)==len(b) and all(equal_tree(x,y) for x,y in zip(a,b))
    return type(a)==type(b) and a==b

def persist_payload(dest,payload):
    dest=Path(dest)
    if dest.exists():
        previous=torch.load(dest,map_location='cpu',weights_only=False)
        if not equal_tree(previous,payload):
            raise ValueError(f'same native attack endpoint payload changed: {dest}')
        return False
    torch.save(payload,dest)
    return True

def main():
    import eval as ev
    original=ev.eval_poisoned_train
    def capture(model, dl_val_set, poisoned_testloader, attacker_payload, attacker_list, args, defense_output, *a, **kw):
        attack=str(getattr(args,'AM','')).upper()
        key={'TECB':'delta_dict','TIFS':'target_vector','VILLIAN':'trigger'}.get(attack)
        if key:
            payload=cpu_tree(attacker_payload)
            if isinstance(payload,dict) and key not in payload: payload={key:payload}
            if attack=='TECB':
                payload.setdefault('target_class',int(getattr(args,'label',0)))
                payload.setdefault('eval_scope',str(getattr(args,'eval_scope','non_target')))
                payload.setdefault('args',{k:cpu_tree(v) for k,v in vars(args).items() if isinstance(v,(str,int,float,bool,type(None)))})
            out=Path(getattr(args,'output_dir',getattr(args,'checkpoint_root','.')))
            out.mkdir(parents=True,exist_ok=True)
            suffix=str(getattr(args,'run_suffix',''))
            endpoint='theta_cl' if suffix.endswith('_theta_cl') else 'theta_s'
            endpoint_path=out/f'attack_payload_{endpoint}.pt'
            fresh=persist_payload(endpoint_path,payload)
            selected='theta_cl' if int(getattr(args,'filter_enable',0)) else 'theta_s'
            canonical=out/'attack_payload.pt'
            if endpoint==selected:
                persist_payload(canonical,payload)
                meta={'schema':'b2v3g_native_attack_payload_v2','attack':attack,
                      'payload_path':str(canonical.resolve()),'payload_sha256':sha(canonical),
                      'endpoint_path':str(endpoint_path.resolve()),'endpoint_sha256':sha(endpoint_path),
                      'selected_endpoint':endpoint,'attacker_list':[int(i) for i in attacker_list],
                      'target_class':int(getattr(args,'label',0))}
                canonical.with_suffix('.pt.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
                print('B2V3_PAYLOAD '+json.dumps(meta,sort_keys=True),flush=True)
            print(('B2V3_PAYLOAD_ENDPOINT ' if fresh else 'B2V3_PAYLOAD_ENDPOINT_REUSED ')+endpoint+' '+str(endpoint_path),flush=True)
        return original(model,dl_val_set,poisoned_testloader,attacker_payload,attacker_list,args,defense_output,*a,**kw)
    ev.eval_poisoned_train=capture
    sys.argv=[str(FILTER_DIR/'train_filter.py'),*sys.argv[1:]]
    runpy.run_path(str(FILTER_DIR/'train_filter.py'),run_name='__main__')

if __name__=='__main__': main()
