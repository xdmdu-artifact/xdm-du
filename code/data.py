   
    
               
             

    
            
               
              
             
    

import torch
import torchvision
import torchvision.transforms as transforms
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import random
from PIL import ImageFile
import os, sys, hashlib, urllib.request, zipfile, subprocess, tarfile
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import time

                                                           
import requests, shutil
import shlex
from tqdm import tqdm
ImageFile.LOAD_TRUNCATED_IMAGES = True                

PARTY_NUM = 1                                            
FEATURE_SLICES = None                                          
PARTY_ROOTS    = None                                             
BM_ALLOC  = "active_gets_dur"                                                                      
BM_ATTACKER_PARTIES = []
BM_ACTIVE_PARTY = None
LAST_DATASET_AUDIT = None

def set_party_num(n: int):
                                    
    global PARTY_NUM
    PARTY_NUM = n
    
def set_bm_alloc(mode: str):
    global BM_ALLOC
    BM_ALLOC = mode

def set_bm_party_roles(attacker_parties=None, active_party=None):
                                                                     
    global BM_ATTACKER_PARTIES, BM_ACTIVE_PARTY
    BM_ATTACKER_PARTIES = [] if attacker_parties is None else [int(p) for p in attacker_parties]
    BM_ACTIVE_PARTY = None if active_party is None else int(active_party)

def get_last_dataset_audit():
    return LAST_DATASET_AUDIT

IMAGENETTE_URLS = {
    "imagenette2": "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz",
    "imagenette2-160": "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz",
    "imagenette2-320": "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz",
}


def _has_imagefolder_split(root: Path) -> bool:
    return (root / "train").is_dir() and (root / "val").is_dir()


def _find_imagenette_root(data_root, preferred_variant):
    explicit_root = os.environ.get("IMAGENETTE_ROOT")
    candidates = []
    if explicit_root:
        candidates.append(Path(explicit_root))
    candidates.extend([
        data_root / preferred_variant,
        data_root / "imagenette2",
        data_root / "imagenette2-160",
        data_root / "imagenette2-320",
    ])
    for candidate in candidates:
        if _has_imagefolder_split(candidate):
            return candidate
    return None


def _safe_extract_tar(archive, destination):
    base = destination.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            target = (base / member.name).resolve()
            if not str(target).startswith(str(base)):
                raise RuntimeError(f"Refusing to extract unsafe tar member: {member.name}")
        tar.extractall(base)


def _download_file(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".tmp")
    print(f"[Imagenette] downloading {url}")
    with urllib.request.urlopen(url) as response, open(tmp_path, "wb") as out_f:
        shutil.copyfileobj(response, out_f)
    os.replace(tmp_path, destination)


def _ensure_imagenette_root(data_root="./data"):
    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    variant = os.environ.get("IMAGENETTE_VARIANT", "imagenette2-160")
    if variant not in IMAGENETTE_URLS:
        supported = ", ".join(sorted(IMAGENETTE_URLS))
        raise ValueError(f"Unsupported IMAGENETTE_VARIANT={variant!r}; expected one of: {supported}")

    existing_root = _find_imagenette_root(data_root, variant)
    if existing_root is not None:
        return existing_root, existing_root.name

    archive = data_root / f"{variant}.tgz"
    if not archive.exists():
        try:
            _download_file(IMAGENETTE_URLS[variant], archive)
        except Exception as exc:
            raise FileNotFoundError(
                "Imagenette data was not found. Put an extracted imagenette2*/ "
                "directory under ./data, or set IMAGENETTE_ROOT to a directory "
                "that contains train/ and val/. Automatic download failed."
            ) from exc

    print(f"[Imagenette] extracting {archive}")
    _safe_extract_tar(archive, data_root)
    extracted_root = _find_imagenette_root(data_root, variant)
    if extracted_root is None:
        raise FileNotFoundError(
            f"Extracted {archive}, but no Imagenette train/val folder was found under {data_root}."
        )
    return extracted_root, extracted_root.name


def _imagenette_image_size() -> int:
    value = os.environ.get("IMAGENETTE_IMAGE_SIZE", "160")
    try:
        image_size = int(value)
    except ValueError as exc:
        raise ValueError(f"IMAGENETTE_IMAGE_SIZE must be an integer, got {value!r}") from exc
    if image_size < 32:
        raise ValueError("IMAGENETTE_IMAGE_SIZE must be at least 32")
    return image_size
    
                                                                             
_EXPECTED_DIM = dict(CH=64, CM55=55, CORR=225, EDH=128, WT=162)

class NonSupportDataset(Exception):
    pass

def get_data(dataname,batch_size):
    global FEATURE_SLICES, PARTY_ROOTS, LAST_DATASET_AUDIT
    LAST_DATASET_AUDIT = None
    data_root = os.environ.get("VFL_DATA_ROOT", "./data")
    worker_count = max(0, int(os.environ.get("VFL_DATALOADER_WORKERS", "2")))

    if dataname == "CIFAR10":
                                                  
                                                                                                            
        cifar_mean = [0.49139968, 0.48215827 ,0.44653124]
        cifar_std = [0.24703233,0.24348505,0.26158768]
        
                                                    
                                                         
                                            
                                                     
                                          
                                    
                                                         
            
        
        transform_for_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(cifar_mean, cifar_std)
        ])
        
                                                   
                                    
                                                         
            
        
        transform_for_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(cifar_mean, cifar_std)
        ])
        
        trainset = torchvision.datasets.CIFAR10(root=data_root, train=True,
                                        download=True, transform=transform_for_train)
        trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size,
                                                shuffle=True, num_workers=worker_count)
        testset = torchvision.datasets.CIFAR10(root=data_root, train=False,
                                            download=True, transform=transform_for_test)
        testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size,
                                                shuffle=False, num_workers=worker_count)
        num_class = 10
        
        trn_x,trn_y = prepared_data(trainset)
        dl_train_set = CIFAR10(trn_x,trn_y)
        val_x,val_y = prepared_data(testset)
        dl_val_set = CIFAR10(val_x,val_y)
        
        poisoned_trainloader = torch.utils.data.DataLoader(dl_train_set, batch_size=batch_size, shuffle=True)
        poisoned_testloader = torch.utils.data.DataLoader(dl_val_set, batch_size=batch_size, shuffle=True)
        
    elif dataname == "CINIC10":
                                                          
                                                                              
        cinic_root = os.path.join(data_root, "cinic-10")
        if os.path.isdir(cinic_root):
            print("CINIC "     )
        else:
            os.makedirs(cinic_root, exist_ok=True)
            os.system("curl -L \
                        https://datashare.is.ed.ac.uk/bitstream/handle/10283/3192/CINIC-10.tar.gz \
                        | tar xz -C " + shlex.quote(cinic_root))
        traindir = os.path.join(cinic_root, 'train')
                                                              
        testdir = os.path.join(cinic_root, 'test')
        
        cinic_mean = [0.47889522, 0.47227842, 0.43047404]
        cinic_std = [0.24205776, 0.23828046, 0.25874835]
        
        train_transform = transforms.Compose([
                                                               
                                                            
                        transforms.ToTensor(),
                        transforms.Normalize(mean=cinic_mean, std=cinic_std)
                    ])
        
        transform = transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize(mean=cinic_mean, std=cinic_std)
                ])
        
        trainset = torchvision.datasets.ImageFolder(root=traindir, transform=train_transform)
        trainloader = torch.utils.data.DataLoader(trainset,
                                                batch_size=batch_size,
                                                shuffle=True,
                                                num_workers=worker_count)

                                                                                               
                                                                   
                                                                     
                                                                   
                                                                    

        testset = torchvision.datasets.ImageFolder(root=testdir, transform=transform)
        testloader = torch.utils.data.DataLoader(testset,
                                                batch_size=batch_size,
                                                shuffle=True,
                                                num_workers=worker_count)
        
        trn_x,trn_y = prepared_data(trainset)
        dl_train_set = CINIC10(trn_x,trn_y)
        val_x,val_y = prepared_data(testset)
        dl_val_set = CINIC10(val_x,val_y)
        
        poisoned_trainloader = torch.utils.data.DataLoader(dl_train_set, batch_size=batch_size, shuffle=True)
        poisoned_testloader = torch.utils.data.DataLoader(dl_val_set, batch_size=batch_size, shuffle=True)
             
        num_class = 10
        
    elif dataname == "BM":
                                
        df = pd.read_csv(os.path.join(data_root, "bank-market", "bank-market.csv"))
        for col in df.select_dtypes("object"):
            if df[col].nunique() == 2:
                df[col] = (df[col] == "yes").astype(int)
        df = pd.get_dummies(df).astype(np.float32)

        target = "deposit"                                   
        feat_df = df.drop(columns=[target])                   

                                                                    
        col_names = feat_df.columns.tolist()
        groups, start, prev = [], 0, col_names[0].split('_')[0]
        for idx, c in enumerate(col_names):
            root = c.split('_')[0]
            if root != prev:
                groups.append((start, idx, prev))                              
                start, prev = idx, root
        groups.append((start, len(col_names), prev))       
        assert len(groups) == 16, f"expected 16 feature groups, got {len(groups)}"
        
        '''
        # ---------- 2. Assign groups to parties ----------
        global FEATURE_SLICES, PARTY_ROOTS  # module-level outputs 
        P   = PARTY_NUM                             # train_new.py  data.set_party_num()
        per = 16 // P
        parties_idx, parties_root = [[] for _ in range(P)], [[] for _ in range(P)]
        g_ptr = 0
        for pid in range(P):
            for _ in range(per):
                s, e, root = groups[g_ptr]
                parties_idx[pid].extend(range(s, e))
                parties_root[pid].append(root)
                g_ptr += 1

        # ---------- 3. Reorder features ----------
        reorder_feat = [i for pid in range(P) for i in parties_idx[pid]]
        feat_df = feat_df.iloc[:, reorder_feat].copy()       # (N, F) 
        '''                                                  
        
        '''
        # duration 
        # ---------- 2a. Pin duration ----------
        global FEATURE_SLICES, PARTY_ROOTS
        force_map = {2: 0, 4: 1, 8: 3}  # party map 
        P         = PARTY_NUM
        force_pid = force_map.get(P, 0)  # use party 0 when P is not mapped

        # Find the duration feature group.
        dur_idx   = next(i for i, (_, _, r) in enumerate(groups) if r == "duration")
        dur_seg   = groups.pop(dur_idx)           # (start, end, "duration")

        parties_idx  = [[] for _ in range(P)]
        parties_root = [[] for _ in range(P)]

        # Assign duration to the pinned party.
        s, e, root   = dur_seg
        parties_idx[force_pid].extend(range(s, e))
        parties_root[force_pid].append(root)
        
        # ---------- 2b. Distribute remaining 15 groups ----------
        per   = 16 // P
        quota = [per] * P
        quota[force_pid] -= 1                 #  1 x

        g_ptr = 0
        for pid in range(P):
            while quota[pid] > 0 and g_ptr < len(groups):
                s, e, root = groups[g_ptr]
                parties_idx[pid].extend(range(s, e))
                parties_root[pid].append(root)
                quota[pid] -= 1
                g_ptr += 1
                
        # ---------- 3. Reorder features ----------
        reorder_feat = [i for pid in range(P) for i in parties_idx[pid]]
        feat_df      = feat_df.iloc[:, reorder_feat].copy()
        '''                                                             
        
        '''
        #duration x poutcome 
        global FEATURE_SLICES, PARTY_ROOTS
        # ---------------- 2a. Pin selected roots -------------------
        FORCE_ROOTS = {"duration", "poutcome"}  # pinned feature roots 
        force_map   = {2: 0, 4: 1, 8: 3}  # party map 
        P   = PARTY_NUM
        force_pid = force_map.get(P, 0)  # use party 0 when P is not mapped

        # Assign each pinned root to the selected party.
        parties_idx  = [[] for _ in range(P)]
        parties_root = [[] for _ in range(P)]

        remain_groups = []
        for seg in groups:
            s, e, root = seg
            if root in FORCE_ROOTS:
                parties_idx[force_pid].extend(range(s, e))
                parties_root[force_pid].append(root)
            else:
                remain_groups.append(seg)

        # ---------------- 2b. Allocate remaining 14 groups -----------------------
        per   = 16 // P
        quota = [per] * P
        quota[force_pid] -= len(FORCE_ROOTS)  #  2 x

        g_ptr = 0
        for pid in range(P):
            while quota[pid] > 0 and g_ptr < len(remain_groups):
                s, e, root = remain_groups[g_ptr]
                parties_idx[pid].extend(range(s, e))
                parties_root[pid].append(root)
                quota[pid] -= 1
                g_ptr += 1

        # ---------------- 3. Reorder features ----------------------
        reorder_feat = [i for pid in range(P) for i in parties_idx[pid]]
        feat_df      = feat_df.iloc[:, reorder_feat].copy()
        '''                                                                             
        
        '''
        ATTACKER_ROOTS = {"balance"}  # balance belongs to the attacker party
        ACTIVE_ROOTS   = {"duration", "poutcome", "contact"}

        P   = PARTY_NUM
        pid_map = {2:(0,1), 4:(1,2), 8:(3,4)}
        force_att_pid, force_act_pid = pid_map.get(PARTY_NUM, (0,1))

        parties_idx  = [[] for _ in range(PARTY_NUM)]
        parties_root = [[] for _ in range(PARTY_NUM)]

        remain_groups = []

        for seg in groups:                       # groups = [(s,e,root), ...]
            s, e, root = seg
            if root in ATTACKER_ROOTS:
                parties_idx[force_att_pid].extend(range(s, e))
                parties_root[force_att_pid].append(root)
            elif root in ACTIVE_ROOTS:
                parties_idx[force_act_pid].extend(range(s, e))
                parties_root[force_act_pid].append(root)
            else:
                remain_groups.append(seg)

        # ---------- 2a. Apply per-party quotas ------------------------------
        per   = 16 // PARTY_NUM
        quota = [per] * PARTY_NUM
        quota[force_att_pid] -= len(ATTACKER_ROOTS)
        quota[force_act_pid] -= len(ACTIVE_ROOTS)

        # ---------- 2b. Distribute remaining groups --------------------------
        g_ptr = 0
        for pid in range(PARTY_NUM):
            while quota[pid] > 0 and g_ptr < len(remain_groups):
                s, e, root = remain_groups[g_ptr]
                parties_idx[pid].extend(range(s, e))
                parties_root[pid].append(root)
                quota[pid] -= 1
                g_ptr     += 1

        # ---------- 3. Reorder features -------------------------------
        reorder_feat = [i for pid in range(PARTY_NUM) for i in parties_idx[pid]]
        feat_df      = feat_df.iloc[:, reorder_feat].copy()
        '''                                                            
        
                                                                               
        global FEATURE_SLICES, PARTY_ROOTS
        P   = PARTY_NUM
        per = 16 // P

        parties_idx  = [[] for _ in range(P)]
        parties_root = [[] for _ in range(P)]

        def _equal_slice():
            g_ptr = 0
            for pid in range(P):
                for _ in range(per):
                    s,e,r = groups[g_ptr]
                    parties_idx[pid].extend(range(s, e))
                    parties_root[pid].append(r)
                    g_ptr += 1

        def _dur_to_att():
                            
            force_map = {2:0, 4:1, 8:3}
            att_pid   = force_map.get(P, 0)

                           
            dur_i = next(i for i,(_,_,r) in enumerate(groups) if r=="duration")
            s,e,r = groups.pop(dur_i)
            parties_idx[att_pid].extend(range(s, e))
            parties_root[att_pid].append(r)

                  
            quota = [per]*P
            quota[att_pid] -= 1
            g_ptr = 0
            for pid in range(P):
                while quota[pid] > 0 and g_ptr < len(groups):
                    s,e,r = groups[g_ptr]
                    parties_idx[pid].extend(range(s, e))
                    parties_root[pid].append(r)
                    quota[pid] -= 1
                    g_ptr += 1

        def _active_gets_dur():
                            
                                                                   
            pid_map = {2:(0,1), 4:(1,2), 8:(3,4)}                       
            att_pid, act_pid = pid_map.get(P, (0,1))
            ATTACKER_ROOTS = {"balance"}
            ACTIVE_ROOTS   = {"duration","poutcome","contact"}

                               
            remain = []
            for (s,e,r) in groups:
                if r in ATTACKER_ROOTS:
                    parties_idx[att_pid].extend(range(s, e))
                    parties_root[att_pid].append(r)
                elif r in ACTIVE_ROOTS:
                    parties_idx[act_pid].extend(range(s, e))
                    parties_root[act_pid].append(r)
                else:
                    remain.append((s,e,r))

                              
            quota = [per]*P
            quota[att_pid] -= len(ATTACKER_ROOTS)
            quota[act_pid] -= len(ACTIVE_ROOTS)
            g_ptr = 0
            for pid in range(P):
                while quota[pid] > 0 and g_ptr < len(remain):
                    s,e,r = remain[g_ptr]
                    parties_idx[pid].extend(range(s, e))
                    parties_root[pid].append(r)
                    quota[pid] -= 1
                    g_ptr += 1

        def _active_gets_dur_v2():
            if P not in {2, 4, 8, 16} or 16 % P != 0:
                raise ValueError("BM active_gets_dur_v2 supports P=2/4/8/16")
            if not BM_ATTACKER_PARTIES or BM_ACTIVE_PARTY is None:
                raise ValueError(
                    "BM active_gets_dur_v2 requires resolved attacker/active roles. "
                    "Call data.set_bm_party_roles() before data.get_data()."
                )

            attacker_pid = int(BM_ATTACKER_PARTIES[0])
            active_pid = int(BM_ACTIVE_PARTY)
            if attacker_pid == active_pid:
                raise ValueError("BM attacker and active party must be different")
            if not (0 <= attacker_pid < P and 0 <= active_pid < P):
                raise ValueError(
                    f"BM role ids out of range for P={P}: attacker={attacker_pid}, active={active_pid}"
                )

            root_to_group = {root: (s, e, root) for s, e, root in groups}
            attacker_root = "balance"
            active_root = "duration"
            if attacker_root not in root_to_group or active_root not in root_to_group:
                raise ValueError("BM semantic roots balance/duration were not found")

            reserved = {
                attacker_pid: [root_to_group[attacker_root]],
                active_pid: [root_to_group[active_root]],
            }
            used_roots = {attacker_root, active_root}
            for pid, segments in reserved.items():
                for s, e, root in segments:
                    parties_idx[pid].extend(range(s, e))
                    parties_root[pid].append(root)

            quota = [16 // P] * P
            quota[attacker_pid] -= 1
            quota[active_pid] -= 1
            remaining = [segment for segment in groups if segment[2] not in used_roots]
            g_ptr = 0
            for pid in range(P):
                while quota[pid] > 0:
                    if g_ptr >= len(remaining):
                        raise ValueError("BM role-aware allocation exhausted semantic roots")
                    s, e, root = remaining[g_ptr]
                    parties_idx[pid].extend(range(s, e))
                    parties_root[pid].append(root)
                    quota[pid] -= 1
                    g_ptr += 1

            if g_ptr != len(remaining):
                raise ValueError("BM role-aware allocation left semantic roots unassigned")
            if any(len(indices) == 0 for indices in parties_idx):
                raise ValueError("BM role-aware allocation produced an empty party")
            if attacker_root not in parties_root[attacker_pid]:
                raise AssertionError("BM attacker did not receive balance")
            if active_root not in parties_root[active_pid]:
                raise AssertionError("BM active party did not receive duration")

                         
        if BM_ALLOC == "equal":
            _equal_slice()
        elif BM_ALLOC == "dur_to_att":
            _dur_to_att()
        elif BM_ALLOC == "active_gets_dur":
            _active_gets_dur()
        elif BM_ALLOC == "active_gets_dur_v2":
            _active_gets_dur_v2()
        else:
            raise ValueError(f"Unknown BM_ALLOC: {BM_ALLOC}")

                                                                  
        reorder_feat = [i for pid in range(P) for i in parties_idx[pid]]
        feat_df      = feat_df.iloc[:, reorder_feat].copy()
        
        
                                                                       
        df = pd.concat([feat_df, df[target]], axis=1)                        

        FEATURE_SLICES = [len(parties_idx[p]) for p in range(P)]
        PARTY_ROOTS    = parties_root                                               
        

                                                                     
        X_train, X_test, y_train, y_test = train_test_split(
            df.drop(columns=[target]),
            df[target],
            test_size=0.2, random_state=42, stratify=df[target])

                                  
        trainset = BankMarketing(X_train, y_train, return_id=True)
        testset  = BankMarketing(X_test,  y_test,  return_id=False)
        trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)
        testloader  = torch.utils.data.DataLoader(testset,  batch_size=batch_size, shuffle=False)

                          
        trn_x, trn_y = prepared_data(trainset)
        val_x, val_y = prepared_data(testset)

                                
        dl_train_set = BankMarketing(trn_x, trn_y, return_id=True)
        poisoned_trainloader = torch.utils.data.DataLoader(dl_train_set, batch_size=batch_size, shuffle=True)
        dl_val_set  = BankMarketing(val_x, val_y, return_id=True)
        poisoned_testloader = torch.utils.data.DataLoader(dl_val_set, batch_size=batch_size, shuffle=True)

                 
        input_size = torch.Size([X_train.shape[1]])
        num_class  = 2
        LAST_DATASET_AUDIT = {
            "dataset": "BM",
            "party_num": int(P),
            "allocation": str(BM_ALLOC),
            "attacker_parties": [int(p) for p in BM_ATTACKER_PARTIES],
            "active_party": None if BM_ACTIVE_PARTY is None else int(BM_ACTIVE_PARTY),
            "party_slices": [int(v) for v in FEATURE_SLICES],
            "party_roots": [[str(root) for root in roots] for roots in PARTY_ROOTS],
            "empty_parties": [
                int(pid) for pid, size in enumerate(FEATURE_SLICES) if int(size) == 0
            ],
            "feature_dim": int(sum(FEATURE_SLICES)),
            "semantic_root_count": int(len(groups)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
        }

    elif dataname == "Imagenette":
        Imagenet_mean=[0.485, 0.456, 0.406]
        Imagenet_std=[0.229, 0.224, 0.225]
        image_size = _imagenette_image_size()
        imagenette_root, imagenette_variant = _ensure_imagenette_root(data_root)
        
        transform_for_train = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(Imagenet_mean, Imagenet_std)
        ])
        
        transform_for_test = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(Imagenet_mean, Imagenet_std)
        ])

        traindir = imagenette_root / "train"
        testdir = imagenette_root / "val"
        trainset = torchvision.datasets.ImageFolder(root=str(traindir), transform=transform_for_train)
        trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size,
                                                shuffle=True, num_workers=worker_count)
        testset = torchvision.datasets.ImageFolder(root=str(testdir), transform=transform_for_test)
        testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size,
                                                shuffle=False, num_workers=worker_count)

        trn_x,trn_y = prepared_data(trainset)
        dl_train_set = Imagenette(trn_x,trn_y)
        val_x,val_y = prepared_data(testset)
        dl_val_set = Imagenette(val_x,val_y)

        poisoned_trainloader = torch.utils.data.DataLoader(dl_train_set, batch_size=batch_size, shuffle=True)
        poisoned_testloader = torch.utils.data.DataLoader(dl_val_set, batch_size=batch_size, shuffle=True)

        train_counts = np.bincount(np.asarray(trainset.targets), minlength=len(trainset.classes)).astype(int).tolist()
        test_counts = np.bincount(np.asarray(testset.targets), minlength=len(testset.classes)).astype(int).tolist()
        LAST_DATASET_AUDIT = {
            "dataset": "Imagenette",
            "root": str(imagenette_root),
            "variant": imagenette_variant,
            "image_size": int(image_size),
            "party_num": int(PARTY_NUM),
            "classes": list(trainset.classes),
            "class_to_index": {name: int(idx) for name, idx in trainset.class_to_idx.items()},
            "train_samples": int(len(trainset)),
            "test_samples": int(len(testset)),
            "train_count_per_class": train_counts,
            "test_count_per_class": test_counts,
            "feature_split": "image_height_stripes",
        }
        
        num_class = 10
    
    else:
        raise NonSupportDataset("Please use CIFAR10, CINIC10, BM, or Imagenette")
                                                                                                                       
    
    if dataname in ["CIFAR10","CINIC10","Imagenette"]:
        egdata, _ = trainset[0]
    else:
                   
        egdata = trainset[0][0]                            
        input_size = egdata.shape
    
    input_size = egdata.shape
                       
    
    return trainloader, testloader, input_size, num_class, trn_x, trn_y, dl_train_set, poisoned_trainloader, val_x, val_y,  dl_val_set, poisoned_testloader

def prepared_data(dataset):
    data, label = [], []
    for idx, item in enumerate(dataset):
        if len(item) == 2:
            x, y = item
        else:
            x, y, _ = item            
        data.append({'id': idx, 'data': x})
        label.append(y)
    return data, label


class CIFAR10(torch.utils.data.Dataset):
    def __init__(self,data,label,transform=None):
        self.data = data
        self.label = label
        self.transform = transform

    def __getitem__(self, item):
        x = self.data[item]['data']
        if not(self.transform is None):
            x = self.transform(x)
        y = self.label[item]
        id = self.data[item]['id']

        return x,y,id

    def __len__(self):
        return len(self.label)
    
class CINIC10(torch.utils.data.Dataset):
    def __init__(self,data,label,transform=None):
        self.data = data
        self.label = label
        self.transform = transform

    def __getitem__(self, item):
        x = self.data[item]['data']
        if not(self.transform is None):
            x = self.transform(x)
        y = self.label[item]
        id = self.data[item]['id']

        return x,y,id

    def __len__(self):
        return len(self.label)

                                
class Imagenette(torch.utils.data.Dataset):
    def __init__(self,data,label,transform=None):
        self.data = data
        self.label = label
        self.transform = transform

    def __getitem__(self, item):
        x = self.data[item]['data']
        if not(self.transform is None):
            x = self.transform(x)
        y = self.label[item]
        id = self.data[item]['id']

        return x,y,id

    def __len__(self):
        return len(self.label)

class BankMarketing(torch.utils.data.Dataset):
       
              
                                                            
                                                                               
       
    def __init__(self, X, y, transform=None, return_id=True):
        self.transform = transform
        self.return_id  = return_id
                                            
        if hasattr(X, "values"):                                              
            self.X = torch.from_numpy(X.values if hasattr(X, "values") else np.asarray(X)).float()
            self.y = torch.from_numpy(y.values if hasattr(y, "values") else np.asarray(y)).long()
            self.ids = torch.arange(len(self.y))
                                                 
        else:                                                         
            self.X = torch.stack([d["data"] for d in X])
            self.y = torch.tensor(y, dtype=torch.long)
            self.ids = torch.tensor([d["id"] for d in X])
        assert len(self.X) == len(self.y) == len(self.ids)

    def __len__(self): return len(self.y)

    def __getitem__(self, idx):
        x = self.X[idx]
        if self.transform:
            x = self.transform(x)
        if self.return_id:
            return x, self.y[idx], int(self.ids[idx])
        else:                                       
            return x, self.y[idx]

