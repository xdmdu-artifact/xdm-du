"""Wrap a standard VFL run checkpoint as a reeval_filter_models-compatible bundle.

Both stored heads are copies of that run's ordinary top model. This enables
fixed-query evaluation of the FILTER-off arm and compatible method checkpoints.
"""
from __future__ import annotations
import argparse, copy, json, sys
from pathlib import Path
import torch

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(PROJECT/'code'))
from reeval_filter_models import _model_from_bundle
from filter_defense import make_filter_bundle, save_filter_bundle

def pack(checkpoint_path: Path, output: Path):
    ckpt=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    if not isinstance(ckpt,dict) or 'model_state_dict' not in ckpt or 'args' not in ckpt:
        raise ValueError('expected standard VFL run bundle with args and model_state_dict')
    args=dict(ckpt['args'])
    run_dir=Path(ckpt.get('output_dir',''))
    manifest_path=run_dir/'run_manifest.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    args={**manifest,**args}
    model_meta=ckpt.get('model') or {}
    args.setdefault('D',args.get('dataset'))
    # Standard run bundles store the attack under 'attack' (AM may be None).
    if args.get('AM') is None and args.get('attack') is not None:
        args['AM']=args['attack']
    if args.get('label') is None and args.get('target_label') is not None:
        args['label']=args['target_label']
    args.setdefault('num_class',2 if str(args.get('D')).upper()=='BM' else 10)
    args.setdefault('top_model_arch',model_meta.get('top_model_arch','ubd_bn'))
    context=dict(ckpt.get('attack_context') or {})
    temp={'training_args':args,'manifest_summary':manifest,
          'attack_context':context,'filter_metadata':{'num_classes':int(args.get('num_class',10))}}
    resolved,model=_model_from_bundle(temp)
    model.load_state_dict(ckpt['model_state_dict'],strict=True)
    model.eval(); clone=copy.deepcopy(model.top).eval()
    payload=context.get('attacker_target_vec_dict')
    packed=make_filter_bundle(model.bottommodels,model.top,clone,payload,manifest,
                              {'num_classes':int(args.get('num_class',10)),
                               'source_checkpoint':str(checkpoint_path.resolve()),
                               'head_role':'ordinary_top_copied_to_both_heads'},
                              resolved.__dict__,context)
    save_filter_bundle(output,packed)
    return output

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('checkpoint',type=Path);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args(); print(pack(a.checkpoint,a.output))
if __name__=='__main__': main()
