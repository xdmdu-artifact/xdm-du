"""Real VFL/FILTER bundle adapter for native_attack_eval_b2v3."""
import copy, json, os, sys
from pathlib import Path
import torch

PROJECT=Path(__file__).resolve().parents[2]
TOOLS=Path(__file__).resolve().parent; CODE=PROJECT/"code"
for p in (str(TOOLS),str(CODE)):
    if p not in sys.path: sys.path.insert(0,p)
from reeval_filter_models import _model_from_bundle
from filter_defense import load_filter_bundle

class Adapter:
    def __init__(self, model, arm, cl_top=None, source_checkpoint=None):
        self.model=model; self.bottommodels=model.bottommodels; self.arm=arm
        self.theta_s=model.top; self.theta_cl=cl_top or model.top
        self.model.eval(); self.theta_s.eval(); self.theta_cl.eval()
        self.source_checkpoint=source_checkpoint
    def eval(self):
        self.model.eval(); self.theta_s.eval(); self.theta_cl.eval(); return self
    def split(self,x):
        # Match Model.forward's image-row partition exactly, preserving remainder in last party.
        p=int(self.model.multies); h=x.size(2); step=h//p
        parts=list(torch.split(x,step,dim=2))
        if len(parts)>p: parts[-2]=torch.cat((parts[-2],parts[-1]),dim=2); parts=parts[:-1]
        if len(parts)!=p: raise ValueError('native model split produced wrong party count')
        return parts
    def defend(self,embeddings,arm):
        self.arm=arm
        return embeddings
    def top(self,embeddings):
        joined=torch.cat(list(embeddings),dim=1)
        head=self.theta_cl if self.arm=='on' else self.theta_s
        return head(joined)

def factory(config):
    arm=config['arm']; bundle_path=Path(config['checkpoint'])
    bundle=torch.load(bundle_path,map_location='cpu',weights_only=False)
    if bundle.get('format')=='filter_models_v1':
        args,model=_model_from_bundle(bundle)
        cl_top=copy.deepcopy(model.top)
        load_filter_bundle(bundle_path,model.bottommodels,model.top,cl_top)
    elif isinstance(bundle,dict) and 'model_state_dict' in bundle:
        # Standard native run checkpoints are packed in memory using the exact
        # reeval model builder; metadata must come from the pinned run manifest.
        values=config.get('training_args')
        if values is None and config.get('run_manifest'):
            values=json.loads(Path(config['run_manifest']).read_text())
        if not isinstance(values,dict): raise ValueError('standard checkpoint requires pinned training_args/run_manifest')
        values=dict(values); values.setdefault('D',values.get('dataset')); values.setdefault('P',values.get('parties',2))
        values.setdefault('DM','NONE'); values.setdefault('num_class',10); values.setdefault('bottomModel_output_dim',50)
        values.setdefault('image_bottom_arch','auto'); values.setdefault('top_model_arch',(bundle.get('model') or {}).get('top_model_arch','ubd_bn'))
        values.setdefault('party_dropout_p',0.0); values.setdefault('party_dropout_mode','independent')
        synthetic={'training_args':values,'manifest_summary':values,'attack_context':bundle.get('attack_context',{}),'filter_metadata':{'num_classes':int(values['num_class'])}}
        args,model=_model_from_bundle(synthetic); model.load_state_dict(bundle['model_state_dict'],strict=True)
        cl_top=copy.deepcopy(model.top)
    else: raise ValueError('checkpoint is neither native VFL nor filter_models_v1 bundle')
    if arm=='on' and bundle.get('format')!='filter_models_v1': raise ValueError('FILTER-on requires a packed FILTER bundle with theta_cl')
    model.top.eval(); cl_top.eval()
    if arm=='on' and config.get('eval_head_role')!='theta_cl': raise ValueError('FILTER-on must explicitly select theta_cl')
    if arm in ('off','v2') and config.get('eval_head_role') not in ('theta_s','v2_cleaned'):
        raise ValueError('off/v2 head role mismatch')
    if arm=='v2':
        v2=config.get('v2_adapter_factory')
        if not v2: raise ValueError('v2 requires a project-specified cleaned inference factory; refusing FILTER-head substitution')
        mod,name=v2.split(':',1); return getattr(__import__(mod,fromlist=[name]),name)(config)
    return Adapter(model,arm,cl_top,bundle.get('source_checkpoint'))
