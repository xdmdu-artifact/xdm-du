"""Build a single cell's native configs from run_filter_campaign outputs."""
import argparse,csv,json,hashlib
from pathlib import Path

def exactly_one(paths,label):
 xs=sorted(set(Path(p).resolve() for p in paths if Path(p).is_file()))
 if len(xs)!=1: raise SystemExit(f'REJECT expected one {label}; found {len(xs)}: {xs}')
 return xs[0]

def campaign_cell(phase,arm,run_id):
 roots=[phase/arm,*sorted(phase.glob(arm+'_retry_*'))]
 candidates=[]
 for root in roots:
  cell=root/f'{arm}_tail16'/run_id
  if not cell.is_dir():continue
  states=list((root/f'{arm}_tail16').glob('progress_shard*of*.json'))
  if states:
   
   if len(states)!=1: raise ValueError('ambiguous progress state files '+str(states))
   state=json.loads(states[0].read_text())
   if run_id not in state.get('done',[]) or run_id in state.get('failed',{}):continue
  manifests=list(cell.rglob('run_manifest.json'));payloads=list(cell.rglob('attack_payload.pt'))
  checkpoints=list(cell.rglob('latest.pt'));bundles=list(cell.rglob('filter_models.pt'))
  if len(manifests)==1 and len(set(payloads))==1 and len(set(checkpoints))==1 and (arm!='on' or len(set(bundles))==1):
   md=json.loads(manifests[0].read_text()); cp=checkpoints[0]; bound=md.get('checkpoint_path') or md.get('checkpoint')
   try: Path(bound).resolve().relative_to(cell.resolve()); cp.resolve().relative_to(cell.resolve()); payloads[0].resolve().relative_to(cell.resolve()); lineage=Path(md.get('output_dir','')).resolve()==manifests[0].parent.resolve()
   except (ValueError,TypeError): lineage=False
   if lineage and md.get('status') in (None,'success','complete','completed','done'):
    candidates.append((manifests[0],cell))
 if not candidates:raise ValueError(f'{arm}: no complete campaign output under {roots}')
 if len(candidates)!=1:raise ValueError(f'{arm}: ambiguous successful manifest/checkpoint lineage {candidates}')
 
 if len(candidates)!=1:raise ValueError(f'{arm}: ambiguous successful manifests/campaign runs: {candidates}')
 return candidates[0][1]

def build(roster,job_table,phase,loader_dir,out_root,run_id,code_root,artifact_root):
 rows={r['run_id']:r for r in csv.DictReader(Path(roster).open(newline='',encoding='utf-8-sig'))}
 if run_id not in rows: raise ValueError('run id missing from roster: '+run_id)
 row=rows[run_id]; jobs=json.loads(Path(job_table).read_text())['jobs']
 matches=[j for j in jobs if j.get('run_id')==run_id]
 if len(matches)!=1: raise ValueError('job table must contain exactly one run: '+run_id)
 job=matches[0]; manifest=job['manifest']; attackers=[int(x) for x in manifest.get('attacker_list',[])]
 if int(row['parties'])!=2 or not attackers or any(x not in (0,1) for x in attackers): raise ValueError('invalid P2 attacker list')
 phase=Path(phase); loader=Path(loader_dir)/f"{row['dataset']}_test.pt"
 roots={a:campaign_cell(phase,a,run_id) for a in ('off','on')}
 products={}
 for arm,root in roots.items():
  manifests=list(root.rglob('run_manifest.json'))
  if not manifests: raise ValueError(f'{arm}: campaign manifest missing under {root}')
  
  if len(manifests)!=1: raise ValueError(f'{arm}: expected unique run manifest, found {manifests}')
  runmanifest=manifests[0]
  bundles=list(runmanifest.parent.rglob('filter_models.pt'))
  payloads=list(runmanifest.parent.rglob('attack_payload.pt'))
  checkpoints=list(root.rglob('latest.pt'))
  checkpoint=exactly_one(checkpoints,arm+' latest.pt')
  if arm=='on': bundle=exactly_one(bundles,arm+' filter_models.pt')
  else: bundle=checkpoint
  products[arm]={'manifest':runmanifest,'bundle':bundle,
                 'payload':exactly_one(payloads,arm+' attack_payload.pt'),
                 'checkpoint':checkpoint}
  if not loader.is_file(): raise FileNotFoundError('fixed loader missing: '+str(loader))
 target=int(manifest.get('target_label',0)); attack=row['attack']; eval_attack='VILLAIN' if attack=='VILLIAN' else attack
 out=Path(out_root)/run_id; out.mkdir(parents=True,exist_ok=True)
 configs={}
 for arm in ('off','on'):
  base=products[arm]
  artifact_source=products[arm]['payload']
  artifact=Path(artifact_root) / run_id / (arm+'.pt')
  cfg={'arm':arm,'run':run_id,'attack':eval_attack,'target':target,'seed':int(row['seed']),
       'attackers':attackers,'checkpoint':str(base['checkpoint'] if arm!='on' else base['bundle']),
       'bottom_weights':str(base['checkpoint'] if arm!='on' else base['bundle']),
       'eval_head':str(base['checkpoint'] if arm!='on' else base['bundle']),
       'run_manifest':str(base['manifest']),'fixed_loader':str(loader.resolve()),
       'artifact':str(artifact.resolve()),'artifact_source_path':str(artifact_source.resolve()),
       'artifact_origin_arm':'on' if arm=='on' else 'off','attack_code':str(Path(code_root).resolve()),
       'adaptive_villain_refinement':False,'preprocessing':{'fixed_loader_sha256':hashlib.sha256(loader.read_bytes()).hexdigest(),'source':'build_fixed_clean_loader_b2v3','dataset':row['dataset']},'factory':'native_model_adapter_factory_b2v3:factory',
       'eval_head_role':'theta_cl' if arm=='on' else ('v2_cleaned' if arm=='v2' else 'theta_s')}
  configs[arm]=cfg
 for arm,cfg in configs.items():
  p=out/(arm+'.json');p.write_text(json.dumps(cfg,indent=2,sort_keys=True)+'\n')
 print('PASS native configs emitted '+run_id+' attackers='+json.dumps(attackers)+' attack='+eval_attack)
 return {a:out/(a+'.json') for a in configs}

def main():
 p=argparse.ArgumentParser();p.add_argument('--roster',type=Path,required=True);p.add_argument('--job-table',type=Path,required=True);p.add_argument('--phase',type=Path,required=True);p.add_argument('--loader-dir',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True);p.add_argument('--run-id',required=True);p.add_argument('--code-root',type=Path,required=True);p.add_argument('--artifact-root',type=Path,required=True);a=p.parse_args()
 build(a.roster,a.job_table,a.phase,a.loader_dir,a.output_root,a.run_id,a.code_root,a.artifact_root)
if __name__=='__main__':main()
