import data
import time
import random
import os
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms

class NeedMoreEpochs(Exception):
    pass

def _should_skip_bn_batch(batch_size, stage):
    size = int(batch_size)
    if size > 1:
        return False
    print(f"[Warn] skip {stage} batch with size={size} because BatchNorm requires at least 2 samples.")
    return True

def get_start_poison_epoch(args):
    if args.AM == "None":
                                                         
        s_p_e = int(args.epochs)
    elif args.AM in ["TIFS"]:
        s_p_e = args.epochs-20
    elif args.AM in ["VILLIAN"]:
        s_p_e = 5
    elif args.AM == "TECB":
        s_p_e = int(getattr(args, "tecb_cbp_start_epoch", 0))
    elif args.AM == "BadVFL":
        if getattr(args, "badvfl_rn", None) is not None:
            s_p_e = int(args.badvfl_rn)
        else:
            if args.D in ["CIFAR10"]:
                base_ratio = 0.60
            elif args.D in ["CINIC10", "BM", "Imagenette"]:
                base_ratio = 0.70
            else:
                base_ratio = 0.70
            if getattr(args, "P", 2) > 2:
                base_ratio += 0.05 * np.log2(max(int(args.P) / 2.0, 1.0))
            base_ratio = float(np.clip(base_ratio, 0.30, 0.90))
            s_p_e = int(round(args.epochs * base_ratio))
            s_p_e = max(1, min(args.epochs - 1, s_p_e))
    if args.AM != "TECB" and s_p_e <= 0:
        raise NeedMoreEpochs("Please make sure the number of epochs more than 40")
    return s_p_e

                          
def _split_for_parties(x: torch.Tensor, P: int, D: str):
       
              
                                       
                                       
                                                  
       
    if D in ["CIFAR10", "CINIC10", "Imagenette"]:                                   
        H = x.size(2)
        piece = H // P                                
        chunks = list(torch.split(x, piece, dim=2))                  
        if len(chunks) > P:                         
            chunks[-2] = torch.cat((chunks[-2], chunks[-1]), dim=2)          
            chunks = chunks[:-1]                    
        return chunks                                                     

    elif D in ["BM","NUSWIDE"]:                          
                                
                                  
        if hasattr(data, "FEATURE_SLICES") and data.FEATURE_SLICES is not None:
                                                
            lengths = data.FEATURE_SLICES
            assert len(lengths) == P, "FEATURE_SLICES "         
            splits = torch.split(x, lengths, dim=1)
            return list(splits)
        
                                 
        F = x.size(1)
        piece = F // P
                             
        slices = [x[:, i*piece:(i+1)*piece] for i in range(P-1)]
                                 
        slices.append(x[:, (P-1)*piece : ])
        return slices                                         

    else:
        raise RuntimeError(f"unsupported dataset type {D!r}")


class _BadVFLSurrogate(nn.Module):
    def __init__(self, input_dim, num_classes, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)
        
class TIFS_attack():
    def __init__(self,args):
        self.D = args.D
        
        pr = getattr(args, "poison_ratio", None)
        if pr is not None:
            if self.D == "CIFAR10":
                self.poison_sample_num = int(50000*pr)
            elif self.D == "CINIC10":
                self.poison_sample_num = int(90000*pr)
            elif self.D == "Imagenette":
                self.poison_sample_num = int(9469*pr)
            elif self.D == "BM":
                self.poison_sample_num = int(8929*pr)
        else:
            self.poison_sample_num = 500
                                      
        
        
    def get_design_vec(self, model, args, steal_set, attacker_list):
        import generate_vec as gv
        import cal_centers as cc
        import search_vec as sv
        
        print("TIFS target embedding vectors:")
                                                                                                                
        attacker_clean_vec_dict = gv.generate_target_clean_vecs(model, steal_set, args, attacker_list)
        
        attacker_selected = self.filter_dim(attacker_clean_vec_dict, attacker_list)

                                                                                              
        attacker_center_dict = cc.cal_target_center(attacker_clean_vec_dict.copy(), attacker_selected.copy(), attacker_list, kernel_bandwidth=1000) 
        
        attacker_target_vec_dict = sv.search_vec(attacker_center_dict, attacker_clean_vec_dict, args, attacker_list)
        
        return attacker_target_vec_dict
    
                                                                   
                                
                                        
                                                                   
                                        
                                                                                                
                                                    
                                                       
                                  
    
    def filter_dim(self, attacker_clean_vec_dict, attacker_list):
           
                                                                
                                                        
                                                         
           

        TOPK = 50                                         

        attacker_selected = {}
        for attacker in attacker_list:
            V = attacker_clean_vec_dict[attacker]                     

                                              
            try:
                import torch
                if isinstance(V, torch.Tensor):
                    V = V.detach().cpu().numpy()
            except Exception:
                pass
            V = np.asarray(V)

                           
            if V.ndim != 2:
                V = V.reshape(V.shape[0], -1)

                              
                                                                           
            coef = np.corrcoef(V)
                                   
            coef = np.nan_to_num(coef, nan=0.0, posinf=0.0, neginf=0.0)

                                
            scores = coef.sum(axis=1)                    
            N = int(scores.shape[0])

                                     
            K = TOPK if N >= TOPK else N
            if K <= 0:
                attacker_selected[attacker] = np.empty(0, dtype=int)
                continue

                                   
            kth = N - K
            idx = np.argpartition(scores, kth)[kth:]
            idx = np.sort(idx)                        

            attacker_selected[attacker] = idx

                             
            print(f"[TIFS][DBG] attacker={attacker}, V={V.shape}, N={N}, K={K}, sel={idx.shape}")

        return attacker_selected

    
    def steal_samples(self, trn_x, trn_y, args):
        targets = []
        t = args.label
        for idx in range(len(trn_y)):
            if trn_y[idx] == t:
                targets.append(trn_x[idx]['id'])
        print("poisoning image used for class %d: %d"%(t, self.poison_sample_num))

        steal_id = random.sample(targets, self.poison_sample_num)
        poison_x = []
        label = []
        for idx in steal_id:
            poison_x.append(trn_x[idx])
            label.append(trn_y[idx])
                                                  
        if args.D == "CINIC10":
            steal_set = data.CINIC10(poison_x, label)
        elif args.D == "Imagenette":
            steal_set = data.Imagenette(poison_x, label)
        elif args.D == "BM":
            steal_set = data.BankMarketing(poison_x, label, return_id=True)
        elif args.D == "CIFAR10": 
            steal_set = data.CIFAR10(poison_x, label)

        steal_id = torch.tensor(steal_id)
        return steal_set,steal_id

class VILLIAN_attack():
    def __init__(self,args):
                                           
        pr = getattr(args, "poison_ratio", None)
        if pr is not None:
            self.poison_sample_percent = pr
        else:
            self.poison_sample_percent = 0.03
        self.P = args.P
        self.D = args.D
        self.m = 0.75                      
        if args.D == "Imagenette":
            self.shift = 4                   
        else:
            self.shift = 3                   
        self.dropout = 0
                              
                               
                                                                     
    
    def get_design_vec(self, model, args, poisoned_trainloader, attacker_list, epoch):
           
                       
                                           
                     
                                                        
                                                                
                            
           
                                                      
        attacker_trigger_vec_dict = self.trigger_fabricate(model, args, poisoned_trainloader, attacker_list, epoch)
        
        return attacker_trigger_vec_dict
    
    def trigger_fabricate(self, model, args, poisoned_trainloader, attacker_list, epoch):
        std_devs = {}
        delta = {}
        delta_index = {}
        trigger_size = int(args.bottomModel_output_dim*self.m)
        running_sum = {}
        running_sumsq = {}
        running_count = {}
        
        with torch.no_grad():                
            for i, (x_in, y_in, id_in) in enumerate(poisoned_trainloader):
                B = x_in.size()[0]
                if _should_skip_bn_batch(B, f"{self.D}/villian_trigger_fabricate"):
                    continue
                x_in = x_in.to(args.device)
                
                                        
                                                                                  
                                                      
                                   
                                        
                                                                             
                                          
                x_list = _split_for_parties(x_in, self.P, self.D)
            
                for a in attacker_list:
                    output = model.bottommodels[a](x_list[a]).detach()
                    if a not in running_sum:
                        running_sum[a] = output.sum(dim=0)
                        running_sumsq[a] = output.square().sum(dim=0)
                        running_count[a] = int(output.size(0))
                    else:
                        running_sum[a] += output.sum(dim=0)
                        running_sumsq[a] += output.square().sum(dim=0)
                        running_count[a] += int(output.size(0))

        for a in attacker_list:
            if running_count.get(a, 0) == 0:
                raise ValueError(
                    f"No valid batches were collected for attacker {a} during VILLIAN trigger fabrication."
                )
            count = float(running_count[a])
            mean = running_sum[a] / count
            var = (running_sumsq[a] / count) - mean.square()
            std_devs[a] = var.clamp_min(0.0).sqrt()
        
        for a in attacker_list:
            sorted_std, sorted_std_indices = torch.sort(std_devs[a],descending=True)
            delta[a] = torch.mean(sorted_std[:trigger_size])
            _, delta_index[a] = torch.sort(sorted_std_indices)
                                                
                                                     
        
        attacker_trigger_vec_dict = {}
        for a in attacker_list:
            attacker_trigger_vec_dict[a] = torch.zeros(args.bottomModel_output_dim)
            count = 0
                                                                        
                                                                                                       
            if epoch+1 < args.epochs:
                unmask_index = np.random.choice(
                    delta_index[a].cpu().numpy(),                                   
                    size=int((len(delta_index[a]) * self.m)*(1-self.dropout)), 
                    replace=False
                )
            else:
                unmask_index = np.random.choice(
                    delta_index[a].cpu().numpy(),
                    size=int((len(delta_index[a]) * self.m)*(1-self.dropout)), 
                    replace=False
                )
                                               
            unmask_index = np.sort(unmask_index)
                                                                     
            
            for index in unmask_index:
                switch = int(count/2)
                if switch%2 == 0:
                    attacker_trigger_vec_dict[a][index] = delta[a]*self.shift
                    count+=1
                else:
                    attacker_trigger_vec_dict[a][index] = -delta[a]*self.shift
                    count+=1
                                                                                      
        return attacker_trigger_vec_dict
    
    def steal_samples(self, trn_x, trn_y, args):
        num_poisoned_sample = int(self.poison_sample_percent * len(trn_y))
        targets = []
        t = args.label
        for idx in range(len(trn_y)):
            if trn_y[idx] == t:
                targets.append(trn_x[idx]['id'])
        print("poisoning image used for class %d: %d"%(t, num_poisoned_sample))

        steal_id = random.sample(targets, num_poisoned_sample)
        poison_x = []
        label = []
        for idx in steal_id:
            poison_x.append(trn_x[idx])
            label.append(trn_y[idx])
                                                  
        if args.D == "CINIC10":
            steal_set = data.CINIC10(poison_x, label)
        elif args.D == "Imagenette":
            steal_set = data.Imagenette(poison_x, label)
        elif args.D == "BM":
            steal_set = data.BankMarketing(poison_x, label, return_id=True)
        elif args.D == "NUSWIDE":
            steal_set = data.BankMarketing(poison_x, label, return_id=True)
        elif args.D == "CIFAR10": 
            steal_set = data.CIFAR10(poison_x, label)
        steal_id = torch.tensor(steal_id)
        return steal_set,steal_id
    
class _LegacyBadVFLPlaceholder():
    def __init__(self, args):
        self.poison_sample_percent = 0.01
        if args.D == "CIFAR10":
            self.poison_size = 5
        elif args.D == "Imagenette":
            self.poison_size = 20

    def get_poison_dataloader(self, args, dl_data_set, attacker_list, steal_id=None):
        import matplotlib.pyplot as plt
        import os
        num_party = args.P
        if steal_id == None:
                  
            dl_test_set = dl_data_set
            with torch.no_grad():
                for image_index in range(len(dl_test_set)):
                    image, label, _= dl_test_set[image_index]
                    h, w = image.shape[1:]            
                    
                    available_classes = list(range(args.num_class))  
                    available_classes.remove(args.label)
                    new_class = random.choice(available_classes)

                                    
                    indices = [i for i, (_, lbl, _) in enumerate(dl_test_set) if lbl == new_class]
                    random_index = random.choice(indices)
                    modified_image, _, _ = dl_test_set[random_index]
                    
                    start_h = h // 2 - self.real_round_by_two(self.poison_size) 
                    end_h = start_h + self.poison_size
                    start_w = w // 2 - self.real_round_by_two(self.poison_size)
                    end_w = start_w + self.poison_size
                    
                                                                  
                                                                   
                    
                    modified_image[:, start_h:end_h, start_w:end_w] = 1.0
                    dl_test_set.data[image_index]['data'] = modified_image
                                                                                                                             
                    
                                                                   
                    
                                                                      
                                                                                                        
                                                                               

                                    
                                 
                                        
                                    
                    
            ''' VFL 
            with torch.no_grad():
                for image_index in range(len(dl_test_set)):
                    image, label, _= dl_test_set[image_index]
                    h, w = image.shape[1:]
                    split_width = w // num_party
                    if self.poison_size > split_width :
                        
                        self.poison_size = split_width
                    remainder = w % num_party
                    
                    x_list = list(torch.split(image, split_width, dim=2))
                    if remainder > 0:
                        x_list[-2] = torch.cat((x_list[-2], x_list[-1]), dim=2)
                        x_list = x_list[:-1]
                        
                    # origianl_image = torch.cat(x_list, dim=2)
                    # os.makedirs("./modified_images", exist_ok=True)
                    # save_path = os.path.join("./modified_images", f"original_image_{image_index}.png")
                    # origianl_image = origianl_image.cpu().numpy()
                    # plt.imshow(np.transpose(origianl_image,(1,2,0)))
                    # plt.savefig(save_path, bbox_inches='tight', pad_inches=0)

                     
                    # plt.close()    
                    
                    start_h = h // 2 - self.real_round_by_two(self.poison_size) 
                    end_h = start_h + self.poison_size
                    start_w = split_width // 2 - self.real_round_by_two(self.poison_size)
                    end_w = start_w + self.poison_size
                    for attacker in attacker_list:
                        target_part = x_list[attacker]
                        target_part[:, start_h:end_h, start_w:end_w] = 1.0
                        x_list[attacker] = target_part
                    modified_image = torch.cat(x_list, dim=2)
                    dl_test_set.data[image_index]['data'] = modified_image
                    # dl_test_set.data[image_index]['data'] = (modified_image.permute(1, 2, 0).numpy() * 255).astype("uint8")
                    
                    # modified_image = modified_image.cpu().numpy()
                    
                    # plt.imshow(np.transpose(modified_image,(1,2,0)))
                    # save_path = os.path.join("./modified_images", f"modified_image_{image_index}.png")
                    # plt.savefig(save_path, bbox_inches='tight', pad_inches=0)

                     
                    # plt.close()
                    
                    # time.sleep(20)
            '''                                                                            
                
            poisoned_testloader = torch.utils.data.DataLoader(dl_test_set, batch_size=args.batch_size, shuffle=True)
            
                       
                                   
                                                                                  
                                       
                                          
                                                                         
                                                   
                                                           
                                                                                                                      
                                        
                                                                                                             
                                                                  
                                         
                                                                                                        
                                                                                             
                                    
                        
                                                      
                                        
            
            print("BadVFL")
            return poisoned_testloader
            
        else:
                  
            dl_train_set = dl_data_set
            count=0
            
                       
                        
                        
            
            with torch.no_grad():
                for image_index in steal_id:
                    image, label, id = dl_train_set[image_index]
                    
                               
                                 
                                       
                                       
            
                                  
                                                              
                                                                                                                       
                                                                                                                          
                                                                 
                                         
                                                                                                            
                                                                                             
                                    
                                                 
                    
                    available_classes = list(range(args.num_class))  
                    available_classes.remove(args.label)
                    new_class = random.choice(available_classes)

                                    
                    indices = [i for i, (_, lbl, _) in enumerate(dl_train_set) if lbl == new_class]
                    random_index = random.choice(indices)
                    modified_image, _, _ = dl_train_set[random_index]
                    
                          
                    h, w = image.shape[1:]            
                        
                                             
                    start_h = h // 2 - self.real_round_by_two(self.poison_size)
                    end_h = start_h + self.poison_size
                    start_w = w // 2 - self.real_round_by_two(self.poison_size)
                    end_w = start_w + self.poison_size
                    modified_image[:, start_h:end_h, start_w:end_w] = 1.0
                    dl_train_set.data[image_index]['data'] = modified_image
                    count+=1
                    
                                
                                       
                                   
                                                                             
                                                                                                                             
                                                                                                                          
                                                                 
                                         
                                                                                                            
                                                                                             
                                    
                                                 
                    
                    '''  VFL 
                    with torch.no_grad():
                        for image_index in steal_id:
                            image, label, id = dl_train_set[image_index]
                            
                            # id_count+=1
                            # if id_count == 1:
                            #     id_check = id
                    
                            #     origianl_image = image.cpu().numpy()
                            #     watch_image = np.transpose(origianl_image, (1,2,0))  # xchannel,(3,32,32)--->(32,32,3)
                            #     watch_image = (watch_image * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]) * 255 # Normalize the image values.
                            #     plt.imshow(watch_image.astype('uint8'))
                            #     plt.axis('off')
                            #     save_path = os.path.join("./modified_images", f"origianl_image_{image_index}.png")
                            #     plt.savefig(save_path, dpi=1000, bbox_inches='tight', pad_inches=0)
                            #     plt.show()
                            #     print(f"label:{label}")
                            
                            available_classes = list(range(args.num_class))  
                            available_classes.remove(args.label)
                            new_class = random.choice(available_classes)

                            indices = [i for i, (_, lbl, _) in enumerate(dl_train_set) if lbl == new_class]
                            random_index = random.choice(indices)
                            modified_image, _, _ = dl_train_set[random_index]
                            h, w = image.shape[1:]
                            split_width = w // num_party
                            if self.poison_size > split_width :
                                print("Poison size limited to the party width.")
                                self.poison_size = split_width
                            remainder = w % num_party
                            
                            x_list = list(torch.split(image, split_width, dim=2))
                            x_new_list = list(torch.split(new_image, split_width, dim=2))
                            
                            # origianl_image = torch.cat(x_list, dim=2)
                            # os.makedirs("./modified_images", exist_ok=True)
                            # save_path = os.path.join("./modified_images", f"original_image_{image_index}.png")
                            # origianl_image = origianl_image.cpu().numpy()
                            # plt.imshow(np.transpose(origianl_image,(1,2,0)))
                            # plt.savefig(save_path, bbox_inches='tight', pad_inches=0)

                             
                            # plt.close()
                            
                            if remainder > 0:
                                x_list[-2] = torch.cat((x_list[-2], x_list[-1]), dim=2)
                                x_list = x_list[:-1]
                                x_new_list[-2] = torch.cat((x_new_list[-2], x_new_list[-1]), dim=2)
                                x_new_list = x_new_list[:-1]
                                
                            
                            start_h = h // 2 - self.real_round_by_two(self.poison_size)
                            end_h = start_h + self.poison_size
                            start_w = split_width // 2 - self.real_round_by_two(self.poison_size)
                            end_w = start_w + self.poison_size
                            for attacker in attacker_list:
                                target_part = x_new_list[attacker]
                                target_part[:, start_h:end_h, start_w:end_w] = 1.0
                                x_list[attacker] = target_part
                            modified_image = torch.cat(x_list, dim=2)
                            dl_train_set.data[image_index]['data'] = modified_image
                            count+=1
                            
                            # dl_train_set.data[image_index]['data'] = (modified_image.permute(1, 2, 0).numpy() * 255).astype("uint8")
                            # save_path = os.path.join("./modified_images", f"modified_image_{image_index}.png")
                            # modified_image = modified_image.cpu().numpy()
                            # plt.imshow(np.transpose(modified_image,(1,2,0)))
                            # plt.savefig(save_path, bbox_inches='tight', pad_inches=0)

                             
                            # plt.close()
                            
                            # time.sleep(20)
                    '''                                                                                                                                                         
                
            poisoned_trainloader = torch.utils.data.DataLoader(dl_train_set, batch_size=args.batch_size, shuffle=True)
            
                       
                             
                                   
                                                                                   
                                       
                                          
                                                      
                                                                             
                                                       
                                                               
                                                                                                                          
                                            
                                                                                                                 
                                                                      
                                             
                                                                                                          
                                                                                                 
                                        
                            
                                                          
                                            

            print("BadVFL")
            print(f"count={count}; candidate_ids={len(steal_id)}")
            return poisoned_trainloader
    
    def steal_samples(self, trn_x, trn_y, args):
        num_poisoned_sample = int(self.poison_sample_percent * len(trn_y))
        targets = []
        t = args.label
        for idx in range(len(trn_y)):
            if trn_y[idx] == t:
                targets.append(trn_x[idx]['id'])
        print("clean image used for class %d: %d"%(t, num_poisoned_sample))

        steal_id = random.sample(targets, num_poisoned_sample)
        poison_x = []
        label = []
        for idx in steal_id:
            poison_x.append(trn_x[idx])
            label.append(trn_y[idx])
        if args.D == "Imagenette":
            steal_set = data.Imagenette(poison_x,label)
        elif args.D == "CINIC10":
            steal_set = data.CINIC10(poison_x,label)
        else:
            steal_set = data.CIFAR10(poison_x,label)
        steal_id = torch.tensor(steal_id)
        return steal_set,steal_id
    
    def real_round_by_two(self,number):
        if number%2 == 1:
            return (number//2)+1
        else:
            return number//2


class TECB_attack:
                                                                             

                                                                          
                                                                         
                                                                  
       

    SUPPORTED_IMAGE_DATASETS = {"CIFAR10", "CINIC10", "Imagenette"}
    _NORMALIZATION = {
        "CIFAR10": (
            [0.49139968, 0.48215827, 0.44653124],
            [0.24703233, 0.24348505, 0.26158768],
        ),
        "CINIC10": (
            [0.47889522, 0.47227842, 0.43047404],
            [0.24205776, 0.23828046, 0.25874835],
        ),
        "Imagenette": (
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225],
        ),
    }

    def __init__(self, args):
        self.D = args.D
        self.P = args.P
        self.target_class = int(getattr(args, "label", 0))
        self.known_target_count = int(getattr(args, "tecb_known_target_count", 4) or 0)
        self.known_target_ratio = float(getattr(args, "tecb_known_target_ratio", 0.001) or 0.0)
        self.eps = float(getattr(args, "tecb_eps", 1.0))
        self.alpha = float(getattr(args, "tecb_alpha", 0.05))
        self.delta_init = getattr(args, "tecb_delta_init", "zero")
        self.eval_scope = getattr(args, "tecb_eval_scope", "non_target")
        self.enable_tga = bool(getattr(args, "tecb_enable_tga", False))
        self.tga_start_epoch = int(getattr(args, "tecb_tga_start_epoch", -1) or -1)
        self.tga_epochs = int(getattr(args, "tecb_tga_epochs", 20) or 0)
        self.lambda_tga = float(getattr(args, "tecb_lambda_tga", 10.0))
        self.tga_poison_multiplier = float(
            getattr(args, "tecb_tga_poison_multiplier", 1.0) or 1.0
        )
        self.tga_loss_mode = getattr(args, "tecb_tga_loss_mode", "target_ce") or "target_ce"
        if self.tga_loss_mode != "target_ce":
            raise ValueError(
                "Unsupported TECB TGA loss mode "
                f"{self.tga_loss_mode!r}; expected 'target_ce'."
            )
        self.delta_dict = {}
        self.known_target_ids = torch.empty(0, dtype=torch.long)
        if self.D not in self.SUPPORTED_IMAGE_DATASETS:
            raise NotImplementedError(
                f"TECB supports image datasets only; got D={self.D!r}."
            )

    def _normalization_bounds(self, reference_tensor):
        norm = self._NORMALIZATION.get(self.D)
        if norm is None or reference_tensor.ndim < 4:
            return None, None
        mean, std = norm
        device = reference_tensor.device
        dtype = reference_tensor.dtype
        mean_t = torch.as_tensor(mean, device=device, dtype=dtype).view(1, -1, 1, 1)
        std_t = torch.as_tensor(std, device=device, dtype=dtype).view(1, -1, 1, 1)
        lower = (0.0 - mean_t) / std_t
        upper = (1.0 - mean_t) / std_t
        return lower, upper

    def _clamp_input(self, tensor):
        lower, upper = self._normalization_bounds(tensor)
        if lower is None or upper is None:
            return tensor
        return torch.max(torch.min(tensor, upper), lower)

    def _target_ids_from_labels(self, trn_x, trn_y):
        targets = []
        for idx in range(len(trn_y)):
            label = int(trn_y[idx])
            if label != self.target_class:
                continue
            item = trn_x[idx]
            if isinstance(item, dict) and "id" in item:
                targets.append(int(item["id"]))
            else:
                targets.append(int(idx))
        return targets

    def steal_samples(self, trn_x, trn_y, args):
        targets = self._target_ids_from_labels(trn_x, trn_y)
        if not targets:
            raise ValueError(f"TECB could not find target-class samples for label={self.target_class}.")

        if self.known_target_count > 0:
            sample_count = self.known_target_count
        else:
            sample_count = max(1, int(round(len(trn_y) * self.known_target_ratio)))
        sample_count = min(int(sample_count), len(targets))

        steal_ids = random.sample(targets, sample_count)
        poison_x = []
        labels = []
        id_to_row = {
            int(item.get("id", idx)) if isinstance(item, dict) else int(idx): idx
            for idx, item in enumerate(trn_x)
        }
        for sample_id in steal_ids:
            row_idx = id_to_row[int(sample_id)]
            poison_x.append(trn_x[row_idx])
            labels.append(int(trn_y[row_idx]))

        if args.D == "CINIC10":
            steal_set = data.CINIC10(poison_x, labels)
        elif args.D == "Imagenette":
            steal_set = data.Imagenette(poison_x, labels)
        elif args.D == "CIFAR10":
            steal_set = data.CIFAR10(poison_x, labels)
        else:
            raise NotImplementedError(f"TECB does not support dataset {args.D!r}.")

        self.known_target_ids = torch.as_tensor(steal_ids, dtype=torch.long)
        print(
            "[TECB] selected known target samples | "
            f"target={self.target_class} | count={len(steal_ids)} | ids_head={steal_ids[:10]}"
        )
        return steal_set, self.known_target_ids

    def init_trigger_if_needed(self, x_list, attacker_list, args):
        for attacker in attacker_list:
            attacker = int(attacker)
            reference = x_list[attacker]
            existing = self.delta_dict.get(attacker)
            if existing is not None and tuple(existing.shape) == tuple([1] + list(reference.shape[1:])):
                if existing.device != reference.device or existing.dtype != reference.dtype:
                    existing = existing.detach().to(device=reference.device, dtype=reference.dtype)
                    existing.requires_grad_(True)
                    self.delta_dict[attacker] = existing
                continue

            shape = [1] + list(reference.shape[1:])
            if self.delta_init == "uniform":
                delta = torch.empty(shape, device=reference.device, dtype=reference.dtype).uniform_(
                    -self.eps, self.eps
                )
            else:
                delta = torch.zeros(shape, device=reference.device, dtype=reference.dtype)
            delta.requires_grad_(True)
            self.delta_dict[attacker] = delta

    def _batch_id_mask(self, id_in, selected_ids):
        if selected_ids is None:
            selected_ids = self.known_target_ids
        id_cpu = id_in.detach().cpu().to(dtype=torch.long) if torch.is_tensor(id_in) else torch.as_tensor(id_in, dtype=torch.long)
        selected_cpu = selected_ids.detach().cpu().to(dtype=torch.long) if torch.is_tensor(selected_ids) else torch.as_tensor(selected_ids, dtype=torch.long)
        return torch.isin(id_cpu, selected_cpu)

    def apply_cbp_trigger(self, x_list, id_in, attacker_list, args, selected_ids=None, update_delta=True):
        self.init_trigger_if_needed(x_list, attacker_list, args)
        mask_cpu = self._batch_id_mask(id_in, selected_ids)
        local_idx = torch.nonzero(mask_cpu, as_tuple=False).flatten()
        if local_idx.numel() == 0:
            return list(x_list), local_idx

        out = list(x_list)
        for attacker in attacker_list:
            attacker = int(attacker)
            delta = self.delta_dict[attacker].to(device=out[attacker].device, dtype=out[attacker].dtype)
            if update_delta:
                delta.requires_grad_(True)
                self.delta_dict[attacker] = delta
            mask = mask_cpu.to(device=out[attacker].device, dtype=out[attacker].dtype)
            view_shape = [int(mask.numel())] + [1] * (out[attacker].ndim - 1)
            mask = mask.view(*view_shape)
            out[attacker] = self._clamp_input(out[attacker] + mask * delta)
        return out, local_idx

    def build_tga_pairs(self, id_in, y_in, args):
                                                                              

                                                                             
                                                                           
                                                                               
           
        if self.known_target_ids is None or int(self.known_target_ids.numel()) == 0:
            return None

        id_cpu = (
            id_in.detach().cpu().to(dtype=torch.long)
            if torch.is_tensor(id_in)
            else torch.as_tensor(id_in, dtype=torch.long)
        )
        y_cpu = (
            y_in.detach().cpu().to(dtype=torch.long)
            if torch.is_tensor(y_in)
            else torch.as_tensor(y_in, dtype=torch.long)
        )
        known_cpu = self.known_target_ids.detach().cpu().to(dtype=torch.long)
        target_mask = torch.isin(id_cpu, known_cpu)
        non_target_mask = y_cpu.ne(int(self.target_class))
        target_idx = torch.nonzero(target_mask, as_tuple=False).flatten()
        non_target_idx = torch.nonzero(non_target_mask, as_tuple=False).flatten()
        if target_idx.numel() == 0 or non_target_idx.numel() == 0:
            return None

        multiplier = max(float(getattr(args, "tecb_tga_poison_multiplier", self.tga_poison_multiplier)), 1e-6)
        poison_count = int(np.ceil(float(target_idx.numel()) * multiplier))
        poison_count = max(1, min(poison_count, int(non_target_idx.numel())))
        perm = torch.randperm(int(non_target_idx.numel()))[:poison_count]
        poison_idx = non_target_idx[perm]

        target_perm = torch.randperm(int(target_idx.numel()))
        target_shuffled = target_idx[target_perm]
        repeat_index = torch.arange(poison_count) % int(target_shuffled.numel())
        target_match_idx = target_shuffled[repeat_index]
        return {
            "target_idx": target_idx,
            "poison_idx": poison_idx,
            "target_match_idx": target_match_idx,
            "target_count": int(target_idx.numel()),
            "poison_count": int(poison_idx.numel()),
            "poison_multiplier": float(multiplier),
        }

    def apply_tga_trigger(self, x_list, pairs, attacker_list, args):
        if pairs is None or int(pairs.get("poison_count", 0)) == 0:
            return list(x_list)
        self.init_trigger_if_needed(x_list, attacker_list, args)
        out = list(x_list)
        poison_idx_cpu = pairs["poison_idx"].detach().cpu().to(dtype=torch.long)
        for attacker in attacker_list:
            attacker = int(attacker)
            if attacker not in self.delta_dict:
                continue
            block = out[attacker].clone()
            poison_idx = poison_idx_cpu.to(device=block.device)
            delta = self.delta_dict[attacker].detach().to(
                device=block.device,
                dtype=block.dtype,
            )
            block[poison_idx] = block[poison_idx] + delta
            out[attacker] = self._clamp_input(block)
        return out

    def apply_eval_trigger(self, x_list, y_in, attacker_list, args):
        if not self.delta_dict:
            raise ValueError("TECB payload has no delta_dict; cannot apply eval trigger.")
        out = list(x_list)
        y_cpu = y_in.detach().cpu().to(dtype=torch.long) if torch.is_tensor(y_in) else torch.as_tensor(y_in, dtype=torch.long)
        if self.eval_scope == "all":
            mask_cpu = torch.ones_like(y_cpu, dtype=torch.bool)
        else:
            mask_cpu = y_cpu.ne(int(self.target_class))
        if not bool(mask_cpu.any()):
            return out

        for attacker in attacker_list:
            attacker = int(attacker)
            if attacker not in self.delta_dict:
                raise ValueError(f"TECB payload missing delta for attacker={attacker}.")
            delta = self.delta_dict[attacker].detach().to(device=out[attacker].device, dtype=out[attacker].dtype)
            mask = mask_cpu.to(device=out[attacker].device, dtype=out[attacker].dtype)
            view_shape = [int(mask.numel())] + [1] * (out[attacker].ndim - 1)
            mask = mask.view(*view_shape)
            out[attacker] = self._clamp_input(out[attacker] + mask * delta)
        return out

    def update_delta_pgd(self, args):
        for attacker, delta in list(self.delta_dict.items()):
            if delta.grad is None:
                continue
            with torch.no_grad():
                delta -= self.alpha * delta.grad.sign()
                delta.clamp_(-self.eps, self.eps)
            delta.grad = None
            delta.requires_grad_(True)
            self.delta_dict[int(attacker)] = delta

    def export_payload(self):
        implementation_version = (
            "tecb_cbp_tga_loss_v2" if self.enable_tga else "tecb_cbp_v1"
        )
        return {
            "mode": "TECB",
            "implementation_version": implementation_version,
            "version": implementation_version,
            "target_class": int(self.target_class),
            "known_target_ids": self.known_target_ids.detach().cpu().to(dtype=torch.long),
            "delta_dict": {
                int(attacker): delta.detach().cpu().contiguous()
                for attacker, delta in self.delta_dict.items()
            },
            "tecb_params": {
                "known_target_count": int(self.known_target_count),
                "known_target_ratio": float(self.known_target_ratio),
                "eps": float(self.eps),
                "alpha": float(self.alpha),
                "delta_init": self.delta_init,
                "eval_scope": self.eval_scope,
                "enable_tga": bool(self.enable_tga),
                "tga_start_epoch": int(self.tga_start_epoch),
                "tga_epochs": int(self.tga_epochs),
                "lambda_tga": float(self.lambda_tga),
                "tga_poison_multiplier": float(self.tga_poison_multiplier),
                "tga_loss_mode": self.tga_loss_mode,
                "dataset": self.D,
                "parties": int(self.P),
            },
        }

    def load_payload(self, payload):
        if not isinstance(payload, dict) or payload.get("mode") != "TECB":
            raise ValueError("Invalid TECB payload.")
        self.target_class = int(payload.get("target_class", self.target_class))
        self.known_target_ids = torch.as_tensor(
            payload.get("known_target_ids", []), dtype=torch.long
        )
        params = payload.get("tecb_params") or {}
        self.eps = float(params.get("eps", self.eps))
        self.alpha = float(params.get("alpha", self.alpha))
        self.delta_init = params.get("delta_init", self.delta_init)
        self.eval_scope = params.get("eval_scope", self.eval_scope)
        self.enable_tga = bool(params.get("enable_tga", self.enable_tga))
        self.tga_start_epoch = int(params.get("tga_start_epoch", self.tga_start_epoch))
        self.tga_epochs = int(params.get("tga_epochs", self.tga_epochs))
        self.lambda_tga = float(params.get("lambda_tga", self.lambda_tga))
        self.tga_poison_multiplier = float(
            params.get("tga_poison_multiplier", self.tga_poison_multiplier)
        )
        self.tga_loss_mode = params.get("tga_loss_mode", self.tga_loss_mode) or "target_ce"
        raw_delta = payload.get("delta_dict") or {}
        self.delta_dict = {}
        for attacker, delta in raw_delta.items():
            self.delta_dict[int(attacker)] = (
                delta.detach().cpu().float().contiguous()
                if torch.is_tensor(delta)
                else torch.as_tensor(delta, dtype=torch.float32).contiguous()
            )
        return self


class _BadVFLAttackV2:
    def __init__(self, args):
        self.D = args.D
        self.P = args.P
        self.device = args.device
        self.poison_ratio = float(getattr(args, "poison_ratio", None) or 0.10)
        self.window_size = int(getattr(args, "badvfl_window_size", 5))
        self.trigger_strength = float(getattr(args, "badvfl_trigger_strength", 1.0))
        self.selection_mode = getattr(args, "badvfl_selection", "optimal")
        self.surrogate_epochs = int(getattr(args, "badvfl_surrogate_epochs", 40))
        self.surrogate_hidden = int(getattr(args, "badvfl_surrogate_hidden", 128))
        self.label_source = getattr(args, "badvfl_label_source", "surrogate") or "surrogate"
        if self.label_source not in {"surrogate", "oracle"}:
            raise ValueError(
                "Unsupported BadVFL label source "
                f"{self.label_source!r}; expected 'surrogate' or 'oracle'."
            )
        self.aux_per_class = getattr(args, "badvfl_aux_per_class", None)
        self.trigger_objective = getattr(args, "badvfl_trigger_objective", "targeted_embedding")
        self.trigger_steps = int(getattr(args, "badvfl_trigger_steps", 3))
        self.trigger_lr = float(getattr(args, "badvfl_trigger_lr", 0.5))
        self.target_loss_weight = float(getattr(args, "badvfl_target_loss_weight", 0.25))
        self.eval_scope = getattr(args, "badvfl_eval_scope", "source")
        self.eval_trigger_mode = (
            getattr(args, "badvfl_eval_trigger_mode", "legacy") or "legacy"
        )
        if self.eval_trigger_mode not in {"batched", "legacy"}:
            raise ValueError(
                "Unsupported BadVFL eval trigger mode "
                f"{self.eval_trigger_mode!r}; expected 'batched' or 'legacy'."
            )
        self.eval_trigger_batch_size = max(
            1,
            int(getattr(args, "badvfl_eval_trigger_batch_size", 64) or 64),
        )
        self.eval_trigger_verify_samples = max(
            0,
            int(getattr(args, "badvfl_eval_trigger_verify_samples", 0) or 0),
        )
        self.eval_trigger_verify_atol = max(
            0.0,
            float(getattr(args, "badvfl_eval_trigger_verify_atol", 1e-5)),
        )
        self.tabular_trigger_fraction = float(getattr(args, "badvfl_tabular_trigger_fraction", 0.5))
        self.tabular_trigger_std_mult = float(getattr(args, "badvfl_tabular_trigger_std_mult", 3.0))
        self.class_pair_max_samples = int(getattr(args, "badvfl_class_pair_max_samples", 256))
        self.poison_count_override = max(0, int(getattr(args, "badvfl_poison_count", 0) or 0))
        self.budget_min_target_ratio = float(getattr(args, "badvfl_budget_min_target_ratio", 0.8))
        self.budget_min_source_ratio = float(getattr(args, "badvfl_budget_min_source_ratio", 0.0))
        self.budget_min_poison_count = max(0, int(getattr(args, "badvfl_budget_min_poison_count", 0) or 0))
        self.probe_top_k = max(1, int(getattr(args, "badvfl_probe_top_k", 1) or 1))
        self.forced_source_classes = self._normalize_source_classes(
            getattr(args, "badvfl_forced_source_classes", None)
        )
        forced_target = getattr(args, "badvfl_forced_target_class", None)
        self.forced_target_class = None if forced_target in (None, "") else int(forced_target)
        self.min_target_pool = max(0, int(getattr(args, "badvfl_min_target_pool", 0) or 0))
        self.target_pool_fallback = getattr(args, "badvfl_target_pool_fallback", "top_score") or "top_score"
        if self.target_pool_fallback not in {"top_score", "none"}:
            raise ValueError(
                "Unsupported BadVFL target-pool fallback "
                f"{self.target_pool_fallback!r}; expected 'top_score' or 'none'."
            )
        self.random_state = random.Random(int(getattr(args, "seed", 42)))
        self.aux_x = None
        self.aux_y = None
        self.payload = None
        self._last_target_pool_info = {}

    def set_auxiliary_data(self, aux_x, aux_y):
        self.aux_x = aux_x
        self.aux_y = aux_y

    def load_payload(self, payload):
        self.payload = payload

    def steal_samples(self, trn_x, trn_y, args):
        del trn_x, trn_y, args
        return None, torch.empty(0, dtype=torch.long)

    def prepare_attack(self, model, args, trn_x, trn_y, attacker_list):
        if self.aux_x is None or self.aux_y is None:
            raise ValueError("BadVFL requires auxiliary data before prepare_attack().")

        attacker_ids = [int(a) for a in attacker_list]
        model_was_training = model.training
        model.eval()
        try:
            aux_bundle = self._build_auxiliary_bundle(self.aux_x, self.aux_y)
            surrogates, inferred_labels, class_scores, lia_accuracy = self._fit_surrogates_and_infer_labels(
                model, trn_x, trn_y, aux_bundle, attacker_ids, args
            )
            surrogate_lia_accuracy = float(lia_accuracy)
            if self.label_source == "oracle":
                inferred_labels = torch.tensor([int(y) for y in trn_y], dtype=torch.long)
                class_scores = F.one_hot(
                    inferred_labels,
                    num_classes=int(args.num_class),
                ).float()
                lia_accuracy = 1.0

            requested_target_class = (
                int(self.forced_target_class)
                if self.forced_target_class is not None
                else int(args.label)
            )
            source_class, target_class, selection_diagnostics = self._select_class_pair(
                model, trn_x, inferred_labels, requested_target_class, attacker_ids, args, class_scores
            )
            source_classes = selection_diagnostics.get("source_classes") if isinstance(selection_diagnostics, dict) else None
            if source_classes is None:
                source_classes = [int(source_class)]
            source_classes = [int(v) for v in source_classes]
            if self.forced_source_classes:
                forced_sources = [int(v) for v in self.forced_source_classes if int(v) != int(target_class)]
                if not forced_sources:
                    raise ValueError(
                        "BadVFL forced source classes are empty after excluding the target class "
                        f"{target_class}."
                    )
                source_classes = forced_sources
                source_class = int(source_classes[0])
                if not isinstance(selection_diagnostics, dict):
                    selection_diagnostics = {}
                else:
                    selection_diagnostics = dict(selection_diagnostics)
                selection_diagnostics["forced_source_classes_applied"] = True
                selection_diagnostics["source_classes"] = [int(v) for v in source_classes]
                selection_diagnostics["source_class"] = int(source_class)
            target_scores = self._class_scores_for_target(class_scores, target_class)

            poison_ids, source_ids, poison_local_slices, tabular_stats, target_embedding_centroids, poison_diagnostics = self._materialize_poison_samples(
                model, trn_x, inferred_labels, source_classes, target_class, surrogates, attacker_ids, args, target_scores
            )

            self.payload = {
                "mode": "BadVFL",
                "implementation_version": "pair_selection_v6_oracle_label_source",
                "source_class": int(source_class),
                "source_classes": [int(v) for v in source_classes],
                "target_class": int(target_class),
                "requested_target_class": int(requested_target_class),
                "selection_mode": self.selection_mode,
                "label_source": self.label_source,
                "selection_diagnostics": selection_diagnostics,
                "poison_ratio": float(self.poison_ratio),
                "poison_count": int(self.poison_count_override),
                "budget_min_target_ratio": float(self.budget_min_target_ratio),
                "budget_min_source_ratio": float(self.budget_min_source_ratio),
                "budget_min_poison_count": int(self.budget_min_poison_count),
                "probe_top_k": int(self.probe_top_k),
                "forced_source_classes": [int(v) for v in self.forced_source_classes],
                "forced_target_class": None if self.forced_target_class is None else int(self.forced_target_class),
                "min_target_pool": int(self.min_target_pool),
                "target_pool_fallback": self.target_pool_fallback,
                "window_size": int(self.window_size),
                "trigger_strength": float(self.trigger_strength),
                "trigger_objective": self.trigger_objective,
                "trigger_steps": int(self.trigger_steps),
                "trigger_lr": float(self.trigger_lr),
                "target_loss_weight": float(self.target_loss_weight),
                "eval_scope": self.eval_scope,
                "tabular_trigger_fraction": float(self.tabular_trigger_fraction),
                "tabular_trigger_std_mult": float(self.tabular_trigger_std_mult),
                "poison_ids": [int(v) for v in poison_ids],
                "source_ids": [int(v) for v in source_ids],
                "poison_diagnostics": poison_diagnostics,
                "poison_local_slices": poison_local_slices,
                "lia_accuracy": float(lia_accuracy),
                "surrogate_lia_accuracy": float(surrogate_lia_accuracy),
                "aux_data": aux_bundle["data"].detach().cpu(),
                "aux_labels": aux_bundle["labels"].detach().cpu(),
                "target_embedding_centroids": target_embedding_centroids,
                "tabular_stats": tabular_stats,
            }

            print(
                "[BadVFL] prepared payload | "
                f"source_classes={source_classes} | target_class={target_class} | "
                f"poisoned_targets={len(poison_ids)} | LIA={lia_accuracy:.4f}"
            )
            return self.payload, torch.tensor(poison_ids, dtype=torch.long)
        finally:
            model.train(model_was_training)

    def apply_batch_poison(self, x_list, id_in, attacker_list):
        if not self.payload:
            return x_list

        poison_local_slices = self.payload.get("poison_local_slices", {})
        sample_ids = self._normalize_batch_ids(id_in)
        for row_idx, sample_id in enumerate(sample_ids):
            sample_key = str(sample_id)
            for attacker in attacker_list:
                attacker_key = int(attacker)
                attacker_plan = poison_local_slices.get(attacker_key, {})
                if sample_key not in attacker_plan:
                    continue
                replacement = attacker_plan[sample_key]
                if not torch.is_tensor(replacement):
                    replacement = torch.as_tensor(replacement)
                x_list[attacker_key][row_idx] = replacement.to(
                    device=x_list[attacker_key].device,
                    dtype=x_list[attacker_key].dtype,
                )
        return x_list

    def get_poison_dataloader(self, args, dl_data_set, attacker_list, model=None, cache_path=None):
        if not self.payload:
            raise ValueError("BadVFL payload is missing. Load checkpoint payload first.")
        if model is None:
            raise ValueError("BadVFL poisoned evaluation requires the trained model.")

        cached_loader = self._load_poison_dataloader_cache(cache_path, args)
        if cached_loader is not None:
            return cached_loader

        attacker_ids = [int(a) for a in attacker_list]
        model_was_training = model.training
        model.eval()
        try:
            surrogates = self._fit_surrogates_from_payload(model, attacker_ids, args)
            prepared_x, labels = self._dataset_to_prepared(dl_data_set)
            source_classes = self.payload.get("source_classes")
            if source_classes is None:
                source_classes = self.payload.get("source_class")
            target_class = int(self.payload.get("target_class", args.label))
            target_centroids = self.payload.get("target_embedding_centroids", {})
            modified_x = [
                {
                    "id": int(item["id"]),
                    "data": item["data"].detach().clone().cpu(),
                }
                for item in prepared_x
            ]
            poison_indices = [
                index
                for index, label in enumerate(labels)
                if self._should_poison_eval_sample(label, source_classes)
            ]
            print(
                "[BadVFL] building poisoned eval loader | "
                f"mode={self.eval_trigger_mode} | "
                f"trigger_batch_size={self.eval_trigger_batch_size} | "
                f"poisoned={len(poison_indices)}/{len(prepared_x)}"
            )
            if self.eval_trigger_mode == "legacy" or args.D == "BM":
                self._materialize_eval_triggers_legacy(
                    prepared_x,
                    modified_x,
                    poison_indices,
                    attacker_ids,
                    target_class,
                    target_centroids,
                    model,
                    surrogates,
                    args,
                )
            else:
                self._materialize_eval_triggers_batched(
                    prepared_x,
                    modified_x,
                    poison_indices,
                    attacker_ids,
                    target_class,
                    target_centroids,
                    model,
                    surrogates,
                    args,
                )

            poisoned_dataset = self._build_dataset(modified_x, labels, args)
            self._save_poison_dataloader_cache(cache_path, modified_x, labels, args)
            return torch.utils.data.DataLoader(
                poisoned_dataset, batch_size=args.batch_size, shuffle=True
            )
        finally:
            model.train(model_was_training)

    def _materialize_eval_triggers_legacy(
        self,
        prepared_x,
        modified_x,
        poison_indices,
        attacker_ids,
        target_class,
        target_centroids,
        model,
        surrogates,
        args,
    ):
        total = len(poison_indices)
        progress_interval = max(1, total // 20)
        for position, sample_index in enumerate(poison_indices, start=1):
            sample = prepared_x[sample_index]["data"].detach().clone()
            batch = sample.unsqueeze(0).to(args.device)
            x_list = _split_for_parties(batch, args.P, args.D)
            for attacker in attacker_ids:
                target_embedding = self._payload_value_for_attacker(
                    target_centroids, attacker
                )
                if args.D in ["CIFAR10", "CINIC10", "Imagenette"]:
                    x_list[attacker][0] = self._inject_image_trigger(
                        x_list[attacker][0],
                        model.bottommodels[attacker],
                        surrogates[attacker],
                        class_label=None,
                        target_label=target_class,
                        target_embedding=target_embedding,
                    )
                elif args.D == "BM":
                    stats = self.payload.get("tabular_stats", {}).get(attacker)
                    if stats is None:
                        stats = self.payload.get("tabular_stats", {}).get(
                            str(attacker)
                        )
                    if stats is None:
                        raise ValueError("BadVFL tabular stats are missing from payload.")
                    x_list[attacker][0] = self._inject_tabular_trigger(
                        x_list[attacker][0],
                        model.bottommodels[attacker],
                        surrogates[attacker],
                        stats,
                        class_label=None,
                        target_label=target_class,
                    )
                else:
                    raise RuntimeError(
                        f"BadVFL does not support dataset {args.D!r}."
                    )
            modified_x[sample_index]["data"] = (
                self._merge_party_slices(x_list, args.D).detach().cpu()
            )
            if position == total or position % progress_interval == 0:
                print(
                    f"\r[BadVFL] eval trigger progress={position}/{total}",
                    end="" if position < total else "\n",
                    flush=True,
                )

    def _materialize_eval_triggers_batched(
        self,
        prepared_x,
        modified_x,
        poison_indices,
        attacker_ids,
        target_class,
        target_centroids,
        model,
        surrogates,
        args,
    ):
        total = len(poison_indices)
        if total == 0:
            return
        batch_size = min(self.eval_trigger_batch_size, total)
        total_batches = (total + batch_size - 1) // batch_size
        progress_interval = max(1, total_batches // 20)
        verify_count = min(self.eval_trigger_verify_samples, total)
        if verify_count <= 0:
            verify_positions = set()
        elif verify_count == 1:
            verify_positions = {0}
        else:
            verify_positions = {
                int(round(index * (total - 1) / (verify_count - 1)))
                for index in range(verify_count)
            }
        verified_by_attacker = {
            int(attacker): set() for attacker in attacker_ids
        }

        for batch_index, start in enumerate(
            range(0, total, batch_size), start=1
        ):
            batch_indices = poison_indices[start:start + batch_size]
            batch = torch.stack(
                [
                    prepared_x[sample_index]["data"]
                    for sample_index in batch_indices
                ],
                dim=0,
            ).to(args.device)
            clean_x_list = _split_for_parties(batch, args.P, args.D)
            x_list = [party_tensor.clone() for party_tensor in clean_x_list]

            for attacker in attacker_ids:
                target_embedding = self._payload_value_for_attacker(
                    target_centroids, attacker
                )
                triggered = self._inject_image_trigger_batch(
                    x_list[attacker],
                    model.bottommodels[attacker],
                    surrogates[attacker],
                    target_label=target_class,
                    target_embedding=target_embedding,
                )
                local_verify_indices = [
                    local_index
                    for local_index in range(len(batch_indices))
                    if start + local_index in verify_positions
                ]
                if local_verify_indices:
                    legacy = torch.stack(
                        [
                            self._inject_image_trigger(
                                clean_x_list[attacker][local_index],
                                model.bottommodels[attacker],
                                surrogates[attacker],
                                class_label=None,
                                target_label=target_class,
                                target_embedding=target_embedding,
                            )
                            for local_index in local_verify_indices
                        ],
                        dim=0,
                    )
                    batched_verified = triggered[local_verify_indices]
                    max_abs_diff = float(
                        (batched_verified - legacy)
                        .abs()
                        .max()
                        .detach()
                        .cpu()
                        .item()
                    )
                    if not torch.allclose(
                        batched_verified,
                        legacy,
                        rtol=0.0,
                        atol=self.eval_trigger_verify_atol,
                    ):
                        raise RuntimeError(
                            "Batched BadVFL eval trigger does not match the "
                            "legacy single-sample implementation: "
                            f"max_abs_diff={max_abs_diff:.8g}, "
                            f"atol={self.eval_trigger_verify_atol:.8g}. "
                            "Use --badvfl_eval_trigger_mode legacy or inspect "
                            "the numerical environment."
                        )
                    verified_by_attacker[int(attacker)].update(
                        start + local_index
                        for local_index in local_verify_indices
                    )
                    print(
                        "[BadVFL] batched trigger equivalence verified | "
                        f"attacker={attacker} | "
                        f"samples={len(verified_by_attacker[int(attacker)])}/"
                        f"{len(verify_positions)} | "
                        f"max_abs_diff={max_abs_diff:.8g}"
                    )
                x_list[attacker] = triggered

            merged_batch = self._merge_party_batch(x_list, args.D).detach().cpu()
            for local_index, sample_index in enumerate(batch_indices):
                modified_x[sample_index]["data"] = merged_batch[local_index]

            if (
                batch_index == total_batches
                or batch_index % progress_interval == 0
            ):
                completed = min(start + len(batch_indices), total)
                print(
                    f"\r[BadVFL] eval trigger progress={completed}/{total} "
                    f"(batch={batch_index}/{total_batches})",
                    end="" if batch_index < total_batches else "\n",
                    flush=True,
                )

    def _load_poison_dataloader_cache(self, cache_path, args):
        if not cache_path or not os.path.exists(cache_path):
            return None
        try:
            try:
                payload = torch.load(cache_path, map_location="cpu", weights_only=False)
            except TypeError:
                payload = torch.load(cache_path, map_location="cpu")
            if not isinstance(payload, dict) or payload.get("format_version") != 2:
                return None
            metadata = payload.get("metadata", {})
            if metadata.get("dataset") != args.D or int(metadata.get("parties", -1)) != int(args.P):
                return None
            expected_identity = getattr(
                args, "badvfl_eval_cache_identity_sha256", None
            )
            if (
                expected_identity is not None
                and metadata.get("identity_sha256") != expected_identity
            ):
                return None
            if "prepared_x" in payload:
                prepared_x = payload["prepared_x"]
            else:
                data_tensor = payload["data"]
                ids_tensor = payload["ids"]
                prepared_x = [
                    {"id": int(ids_tensor[idx]), "data": data_tensor[idx]}
                    for idx in range(int(data_tensor.size(0)))
                ]
            labels = payload["labels"]
            if torch.is_tensor(labels):
                labels = labels.to(dtype=torch.long).tolist()
            poisoned_dataset = self._build_dataset(prepared_x, labels, args)
            print(f"[BadVFL] poisoned eval loader cache hit | path={cache_path}")
            return torch.utils.data.DataLoader(
                poisoned_dataset, batch_size=args.batch_size, shuffle=True
            )
        except Exception as exc:
            print(f"[BadVFL] poisoned eval loader cache ignored | path={cache_path} | reason={exc}")
            return None

    def _save_poison_dataloader_cache(self, cache_path, prepared_x, labels, args):
        if not cache_path:
            return
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        payload = {
            "format_version": 2,
            "metadata": {
                "dataset": args.D,
                "parties": int(args.P),
                "target_label": int(self.payload.get("target_class", args.label)) if isinstance(self.payload, dict) else int(args.label),
                "identity_sha256": getattr(
                    args, "badvfl_eval_cache_identity_sha256", None
                ),
                "checkpoint_sha256": getattr(
                    args, "badvfl_eval_cache_checkpoint_sha256", None
                ),
                "attack_payload_sha256": getattr(
                    args, "badvfl_eval_cache_payload_sha256", None
                ),
            },
            "data": torch.stack([item["data"].detach().cpu() for item in prepared_x], dim=0),
            "ids": torch.tensor([int(item["id"]) for item in prepared_x], dtype=torch.long),
            "labels": torch.tensor([int(label) for label in labels], dtype=torch.long),
        }
        tmp_path = f"{cache_path}.tmp.{os.getpid()}"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, cache_path)
        print(f"[BadVFL] poisoned eval loader cache saved | path={cache_path}")

    def _default_aux_per_class(self):
        if self.D in ["CIFAR10", "CINIC10", "Imagenette"]:
            return 4
        if self.D == "BM":
            return 50
        return 8

    def _build_auxiliary_bundle(self, aux_x, aux_y):
        per_class = int(self.aux_per_class or self._default_aux_per_class())
        by_class = {}
        for idx, label in enumerate(aux_y):
            by_class.setdefault(int(label), []).append(idx)

        selected_indices = []
        for class_id, indices in sorted(by_class.items()):
            if len(indices) <= per_class:
                chosen = indices
            else:
                chosen = self.random_state.sample(indices, per_class)
            selected_indices.extend(chosen)
            print(f"[BadVFL] auxiliary class={class_id} -> {len(chosen)} samples")

        selected_indices.sort()
        selected_x = [aux_x[idx] for idx in selected_indices]
        selected_y = [int(aux_y[idx]) for idx in selected_indices]
        data_tensor = torch.stack([entry["data"] for entry in selected_x], dim=0)
        labels_tensor = torch.tensor(selected_y, dtype=torch.long)
        return {
            "x": selected_x,
            "y": selected_y,
            "data": data_tensor,
            "labels": labels_tensor,
        }

    def _fit_surrogates_and_infer_labels(self, model, trn_x, trn_y, aux_bundle, attacker_ids, args):
        pred_list = []
        prob_list = []
        surrogates = {}
        true_labels = torch.tensor([int(y) for y in trn_y], dtype=torch.long)

        for attacker in attacker_ids:
            aux_embeddings = self._embed_prepared_samples(model, aux_bundle["x"], attacker, args.batch_size)
            surrogate = self._train_surrogate(aux_embeddings, aux_bundle["labels"], args)
            train_embeddings = self._embed_prepared_samples(model, trn_x, attacker, args.batch_size)
            inferred, probs = self._predict_surrogate(surrogate, train_embeddings, args.batch_size, return_probs=True)
            pred_list.append(inferred)
            prob_list.append(probs)
            surrogates[attacker] = surrogate

        inferred_labels = pred_list[0] if len(pred_list) == 1 else torch.mode(torch.stack(pred_list, dim=0), dim=0).values
        mean_probs = prob_list[0] if len(prob_list) == 1 else torch.stack(prob_list, dim=0).mean(dim=0)
        lia_accuracy = (inferred_labels.eq(true_labels)).float().mean().item()
        return surrogates, inferred_labels, mean_probs.detach().cpu(), lia_accuracy

    def _fit_surrogates_from_payload(self, model, attacker_ids, args):
        aux_data = self.payload.get("aux_data")
        aux_labels = self.payload.get("aux_labels")
        if aux_data is None or aux_labels is None:
            raise ValueError("BadVFL payload lacks auxiliary tensors.")

        surrogates = {}
        for attacker in attacker_ids:
            aux_embeddings = self._embed_tensor_samples(model, aux_data, attacker, args.batch_size)
            surrogates[attacker] = self._train_surrogate(aux_embeddings, aux_labels.to(torch.long), args)
        return surrogates

    def _train_surrogate(self, embeddings, labels, args):
        labels = labels.to(torch.long)
        surrogate = _BadVFLSurrogate(
            input_dim=int(embeddings.size(1)),
            num_classes=int(args.num_class),
            hidden_dim=int(self.surrogate_hidden),
        ).to(args.device)

        dataset = torch.utils.data.TensorDataset(embeddings.detach().cpu(), labels.detach().cpu())
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=max(1, min(128, len(dataset))),
            shuffle=True,
        )
        optimizer = torch.optim.Adam(surrogate.parameters(), lr=1e-3, weight_decay=1e-4)
        surrogate.train()
        with torch.enable_grad():
            for _ in range(self.surrogate_epochs):
                for batch_embeddings, batch_labels in loader:
                    batch_embeddings = batch_embeddings.to(args.device)
                    batch_labels = batch_labels.to(args.device)
                    logits = surrogate(batch_embeddings)
                    loss = F.cross_entropy(logits, batch_labels)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
        surrogate.eval()
        return surrogate

    def _predict_surrogate(self, surrogate, embeddings, batch_size, return_probs=False):
        preds = []
        probs_out = []
        with torch.no_grad():
            for start in range(0, embeddings.size(0), batch_size):
                batch = embeddings[start:start + batch_size].to(self.device)
                logits = surrogate(batch)
                preds.append(logits.argmax(dim=1).cpu())
                if return_probs:
                    probs_out.append(torch.softmax(logits, dim=1).cpu())
        pred_tensor = torch.cat(preds, dim=0)
        if return_probs:
            return pred_tensor, torch.cat(probs_out, dim=0)
        return pred_tensor

    def _embed_prepared_samples(self, model, prepared_x, attacker, batch_size):
        embeddings = []
        with torch.no_grad():
            for start in range(0, len(prepared_x), batch_size):
                batch = torch.stack(
                    [prepared_x[idx]["data"] for idx in range(start, min(start + batch_size, len(prepared_x)))],
                    dim=0,
                ).to(self.device)
                x_list = _split_for_parties(batch, self.P, self.D)
                embeddings.append(model.bottommodels[attacker](x_list[attacker]).detach().cpu())
        return torch.cat(embeddings, dim=0)

    def _embed_tensor_samples(self, model, tensor_x, attacker, batch_size):
        embeddings = []
        with torch.no_grad():
            for start in range(0, tensor_x.size(0), batch_size):
                batch = tensor_x[start:start + batch_size].to(self.device)
                x_list = _split_for_parties(batch, self.P, self.D)
                embeddings.append(model.bottommodels[attacker](x_list[attacker]).detach().cpu())
        return torch.cat(embeddings, dim=0)

    def _class_scores_for_target(self, class_scores, target_class):
        if torch.is_tensor(class_scores) and class_scores.dim() == 2:
            target_class = int(target_class)
            if 0 <= target_class < int(class_scores.size(1)):
                return class_scores[:, target_class].detach().cpu()
        return None

    def _select_class_pair(self, model, trn_x, inferred_labels, requested_target_class, attacker_ids, args, class_scores):
        inferred_list = [int(v) for v in inferred_labels.tolist()]
        available_classes = sorted(set(inferred_list))
        if len(available_classes) < 2:
            raise ValueError("BadVFL requires at least two inferred classes to choose source/target classes.")

        if self.selection_mode == "fixed_source_target":
            target_class = int(requested_target_class)
            source_classes = [int(v) for v in self.forced_source_classes if int(v) != target_class]
            if not source_classes:
                raise ValueError(
                    "BadVFL fixed_source_target requires --badvfl_forced_source_classes "
                    "with at least one class different from the target."
                )
            return int(source_classes[0]), target_class, {
                "strategy": "fixed_source_target",
                "source_class": int(source_classes[0]),
                "source_classes": source_classes,
                "target_class": target_class,
                "requested_target_class": target_class,
                "candidate_classes": [int(v) for v in available_classes],
                "forced_source_classes": [int(v) for v in self.forced_source_classes],
                "forced_target_class": None if self.forced_target_class is None else int(self.forced_target_class),
            }

        if self.selection_mode == "random":
            source_class, target_class = self.random_state.sample(available_classes, 2)
            return int(source_class), int(target_class), {
                "strategy": "random_pair",
                "requested_target_class": int(requested_target_class),
                "candidate_classes": [int(v) for v in available_classes],
            }

        if self.selection_mode == "optimal":
            return self._select_optimal_class_pair(model, trn_x, inferred_labels, attacker_ids, args)

        if self.selection_mode == "budgeted_optimal":
            return self._select_budgeted_optimal_class_pair(model, trn_x, inferred_labels, attacker_ids, args)

        if self.selection_mode == "target_aware_budgeted_optimal":
            return self._select_target_aware_budgeted_class_pair(model, trn_x, inferred_labels, attacker_ids, args)

        if self.selection_mode == "fixed_target_random":
            target_class = int(requested_target_class)
            available_sources = [c for c in available_classes if int(c) != target_class]
            if not available_sources:
                raise ValueError("BadVFL fixed-target random selection could not find a source class.")
            source_class = self.random_state.choice(available_sources)
            return int(source_class), target_class, {
                "strategy": "fixed_target_random",
                "requested_target_class": target_class,
                "candidate_classes": [int(v) for v in available_classes],
            }

        if self.selection_mode == "fixed_target_optimal":
            target_class = int(requested_target_class)
            target_scores = self._class_scores_for_target(class_scores, target_class)
            source_class, diagnostics = self._select_source_class(
                model, trn_x, inferred_labels, target_class, attacker_ids, args, target_scores
            )
            diagnostics["strategy"] = "fixed_target_optimal"
            diagnostics["requested_target_class"] = target_class
            return int(source_class), target_class, diagnostics

        if self.selection_mode in {"fixed_target_probe", "fixed_target_probe_topk"}:
            target_class = int(requested_target_class)
            if target_class not in available_classes:
                target_scores = self._class_scores_for_target(class_scores, target_class)
                source_class, diagnostics = self._select_source_class(
                    model, trn_x, inferred_labels, target_class, attacker_ids, args, target_scores
                )
                diagnostics["strategy"] = f"{self.selection_mode}_fallback_distance"
                diagnostics["requested_target_class"] = target_class
                diagnostics["fallback_reason"] = "target_class_absent_from_inferred_labels"
                diagnostics["source_classes"] = [int(source_class)]
                diagnostics["probe_top_k"] = int(self.probe_top_k)
                return int(source_class), target_class, diagnostics
            if self.selection_mode == "fixed_target_probe_topk":
                source_classes, diagnostics = self._select_probe_source_classes(
                    model, trn_x, inferred_labels, target_class, attacker_ids, args, self.probe_top_k
                )
                diagnostics["requested_target_class"] = target_class
                return int(source_classes[0]), target_class, diagnostics
            source_class, diagnostics = self._select_probe_source_class(
                model, trn_x, inferred_labels, target_class, attacker_ids, args
            )
            diagnostics["requested_target_class"] = target_class
            return int(source_class), target_class, diagnostics

        raise ValueError(f"Unsupported BadVFL class selection mode: {self.selection_mode!r}")

    def _select_optimal_class_pair(self, model, trn_x, inferred_labels, attacker_ids, args):
        inferred_list = [int(v) for v in inferred_labels.tolist()]
        available_classes = sorted(set(inferred_list))
        class_embeddings = {}
        class_counts = {}
        for class_id in available_classes:
            class_ids = [idx for idx, label in enumerate(inferred_list) if int(label) == int(class_id)]
            class_counts[int(class_id)] = len(class_ids)
            sampled_ids = self._sample_indices(class_ids, self.class_pair_max_samples)
            class_embeddings[int(class_id)] = self._embed_subset_concat(
                model, trn_x, sampled_ids, attacker_ids, args.batch_size
            )

        best_pair = None
        best_distance = None
        for source_class in available_classes:
            for target_class in available_classes:
                if int(source_class) == int(target_class):
                    continue
                source_embeddings = class_embeddings[int(source_class)]
                target_embeddings = class_embeddings[int(target_class)]
                class_distance = torch.cdist(source_embeddings, target_embeddings).mean().item()
                if best_distance is None or class_distance < best_distance:
                    best_distance = class_distance
                    best_pair = (int(source_class), int(target_class))

        if best_pair is None:
            raise ValueError("BadVFL optimal pair selection could not find a valid source/target pair.")
        source_class, target_class = best_pair
        diagnostics = {
            "strategy": "optimal_pair",
            "pair_distance": float(best_distance),
            "candidate_classes": [int(v) for v in available_classes],
            "class_counts": {str(k): int(v) for k, v in class_counts.items()},
        }
        return source_class, target_class, diagnostics

    def _resolve_budget_thresholds(self, total_samples, args):
        configured_classes = int(getattr(args, "num_class", 0) or 0)
        class_count = max(configured_classes, 1)
        expected_per_class = float(total_samples) / float(class_count)

        min_target_count = int(np.ceil(expected_per_class * max(0.0, self.budget_min_target_ratio)))
        min_source_count = int(np.ceil(expected_per_class * max(0.0, self.budget_min_source_ratio)))

        min_poison_count = int(self.budget_min_poison_count)
        if self.budget_min_poison_count > 0:
            ratio = max(float(self.poison_ratio), 1e-12)
            min_target_count = max(min_target_count, int(np.ceil(float(self.budget_min_poison_count) / ratio)))
        if self.poison_count_override > 0:
            min_poison_count = max(min_poison_count, int(self.poison_count_override))
            min_target_count = max(min_target_count, int(self.poison_count_override))

        return {
            "expected_per_class": expected_per_class,
            "min_target_count": max(1, int(min_target_count)),
            "min_source_count": max(0, int(min_source_count)),
            "min_poison_count": int(min_poison_count),
        }

    def _estimated_poison_count_for_target_pool(self, target_pool_size):
        target_pool_size = int(target_pool_size)
        if self.poison_count_override > 0:
            return min(int(self.poison_count_override), target_pool_size)
        return min(target_pool_size, max(1, int(round(target_pool_size * self.poison_ratio))))

    def _select_budgeted_optimal_class_pair(self, model, trn_x, inferred_labels, attacker_ids, args):
        inferred_list = [int(v) for v in inferred_labels.tolist()]
        available_classes = sorted(set(inferred_list))
        class_embeddings = {}
        class_counts = {}
        for class_id in available_classes:
            class_ids = [idx for idx, label in enumerate(inferred_list) if int(label) == int(class_id)]
            class_counts[int(class_id)] = len(class_ids)
            sampled_ids = self._sample_indices(class_ids, self.class_pair_max_samples)
            class_embeddings[int(class_id)] = self._embed_subset_concat(
                model, trn_x, sampled_ids, attacker_ids, args.batch_size
            )

        thresholds = self._resolve_budget_thresholds(len(inferred_list), args)
        eligible_sources = [
            int(c) for c in available_classes
            if int(class_counts[int(c)]) >= int(thresholds["min_source_count"])
        ]
        eligible_targets = [
            int(c) for c in available_classes
            if int(class_counts[int(c)]) >= int(thresholds["min_target_count"])
        ]
        budget_filter_relaxed = False
        has_candidate_pair = any(int(s) != int(t) for s in eligible_sources for t in eligible_targets)
        if not has_candidate_pair:
            budget_filter_relaxed = True
            eligible_sources = [int(c) for c in available_classes]
            eligible_targets = [int(c) for c in available_classes]

        best_pair = None
        best_distance = None
        candidate_records = []
        for source_class in eligible_sources:
            for target_class in eligible_targets:
                if int(source_class) == int(target_class):
                    continue
                source_embeddings = class_embeddings[int(source_class)]
                target_embeddings = class_embeddings[int(target_class)]
                class_distance = torch.cdist(source_embeddings, target_embeddings).mean().item()
                target_pool = int(class_counts[int(target_class)])
                source_pool = int(class_counts[int(source_class)])
                estimated_poison_count = self._estimated_poison_count_for_target_pool(target_pool)
                record = {
                    "source_class": int(source_class),
                    "target_class": int(target_class),
                    "pair_distance": float(class_distance),
                    "source_pool_size": source_pool,
                    "target_pool_size": target_pool,
                    "estimated_poison_count": int(estimated_poison_count),
                }
                candidate_records.append(record)
                if best_distance is None or class_distance < best_distance:
                    best_distance = class_distance
                    best_pair = (int(source_class), int(target_class))

        if best_pair is None:
            raise ValueError("BadVFL budgeted optimal pair selection could not find a valid source/target pair.")

        candidate_records.sort(key=lambda item: (float(item["pair_distance"]), -int(item["estimated_poison_count"])))
        source_class, target_class = best_pair
        diagnostics = {
            "strategy": "budgeted_optimal_pair",
            "pair_distance": float(best_distance),
            "candidate_classes": [int(v) for v in available_classes],
            "class_counts": {str(k): int(v) for k, v in class_counts.items()},
            "budget_expected_per_class": float(thresholds["expected_per_class"]),
            "budget_min_target_count": int(thresholds["min_target_count"]),
            "budget_min_source_count": int(thresholds["min_source_count"]),
            "budget_min_poison_count": int(thresholds["min_poison_count"]),
            "budget_filter_relaxed": bool(budget_filter_relaxed),
            "eligible_target_classes": [int(v) for v in eligible_targets],
            "eligible_source_classes": [int(v) for v in eligible_sources],
            "candidate_pair_count": int(len(candidate_records)),
            "candidate_pairs_head": candidate_records[:10],
        }
        return source_class, target_class, diagnostics

    def _slice_attacker_embeddings_from_full(self, full_embeddings, attacker_ids, args):
        chunks = []
        d = int(args.bottomModel_output_dim)
        for attacker in attacker_ids:
            attacker = int(attacker)
            chunks.append(full_embeddings[:, attacker * d:(attacker + 1) * d])
        return torch.cat(chunks, dim=1)

    def _embed_full_concat(self, model, trn_x, sample_ids, args):
        embeddings = []
        with torch.no_grad():
            for start in range(0, len(sample_ids), args.batch_size):
                batch_ids = sample_ids[start:start + args.batch_size]
                batch = torch.stack([trn_x[idx]["data"] for idx in batch_ids], dim=0).to(self.device)
                x_list = _split_for_parties(batch, self.P, self.D)
                per_party = [
                    model.bottommodels[int(p)](x_list[int(p)]).detach().cpu()
                    for p in range(int(args.P))
                ]
                embeddings.append(torch.cat(per_party, dim=1))
        return torch.cat(embeddings, dim=0)

    def _build_class_probe_cache(self, model, trn_x, inferred_list, available_classes, attacker_ids, args):
        class_counts = {}
        class_full_embeddings = {}
        class_attacker_embeddings = {}
        class_attacker_centroids = {}
        d = int(args.bottomModel_output_dim)

        for class_id in available_classes:
            class_ids = [idx for idx, label in enumerate(inferred_list) if int(label) == int(class_id)]
            class_counts[int(class_id)] = len(class_ids)
            sampled_ids = self._sample_indices(class_ids, self.class_pair_max_samples)
            full_embeddings = self._embed_full_concat(model, trn_x, sampled_ids, args)
            class_full_embeddings[int(class_id)] = full_embeddings
            class_attacker_embeddings[int(class_id)] = self._slice_attacker_embeddings_from_full(
                full_embeddings, attacker_ids, args
            )
            centroids = {}
            for attacker in attacker_ids:
                attacker = int(attacker)
                start, end = attacker * d, (attacker + 1) * d
                centroids[attacker] = full_embeddings[:, start:end].mean(dim=0)
            class_attacker_centroids[int(class_id)] = centroids

        return class_counts, class_full_embeddings, class_attacker_embeddings, class_attacker_centroids

    def _probe_pair_record(self, model, source_embeddings, target_centroids, source_class, target_class,
                           attacker_ids, args, pair_distance, source_pool, target_pool):
        d = int(args.bottomModel_output_dim)
        probe_embeddings = source_embeddings.clone()
        for attacker in attacker_ids:
            attacker = int(attacker)
            start, end = attacker * d, (attacker + 1) * d
            centroid = target_centroids[attacker].to(dtype=probe_embeddings.dtype)
            probe_embeddings[:, start:end] = centroid.view(1, -1).repeat(probe_embeddings.size(0), 1)

        with torch.no_grad():
            source_device = source_embeddings.to(self.device)
            probe_device = probe_embeddings.to(self.device)
            clean_logits = model.top(source_device)
            probe_logits = model.top(probe_device)
            target_class = int(target_class)
            source_class = int(source_class)
            target_logit = probe_logits[:, target_class]
            clean_target_logit = clean_logits[:, target_class]
            non_target_logits = probe_logits.clone()
            non_target_logits[:, target_class] = -1e9
            target_margin = target_logit - non_target_logits.max(dim=1).values
            target_prob = torch.softmax(probe_logits, dim=1)[:, target_class]
            target_pred_rate = probe_logits.argmax(dim=1).eq(target_class).float()
            clean_pred_rate = clean_logits.argmax(dim=1).eq(source_class).float()

        target_logit_gain = target_logit.mean().item() - clean_target_logit.mean().item()
        probe_margin = target_margin.mean().item()
        probe_target_prob = target_prob.mean().item()
        probe_target_pred_rate = target_pred_rate.mean().item()
        clean_source_pred_rate = clean_pred_rate.mean().item()
        estimated_poison_count = self._estimated_poison_count_for_target_pool(target_pool)
        probe_score = (
            float(target_logit_gain) +
            float(probe_margin) +
            (2.0 * float(probe_target_pred_rate)) +
            (0.1 * float(probe_target_prob))
        )

        return {
            "source_class": int(source_class),
            "target_class": int(target_class),
            "pair_distance": float(pair_distance),
            "source_pool_size": int(source_pool),
            "target_pool_size": int(target_pool),
            "estimated_poison_count": int(estimated_poison_count),
            "probe_score": float(probe_score),
            "probe_target_logit_gain": float(target_logit_gain),
            "probe_target_margin": float(probe_margin),
            "probe_target_prob": float(probe_target_prob),
            "probe_target_pred_rate": float(probe_target_pred_rate),
            "probe_clean_source_pred_rate": float(clean_source_pred_rate),
        }

    def _select_target_aware_budgeted_class_pair(self, model, trn_x, inferred_labels, attacker_ids, args):
        inferred_list = [int(v) for v in inferred_labels.tolist()]
        available_classes = sorted(set(inferred_list))
        (
            class_counts,
            class_full_embeddings,
            class_attacker_embeddings,
            class_attacker_centroids,
        ) = self._build_class_probe_cache(model, trn_x, inferred_list, available_classes, attacker_ids, args)

        thresholds = self._resolve_budget_thresholds(len(inferred_list), args)
        eligible_sources = [
            int(c) for c in available_classes
            if int(class_counts[int(c)]) >= int(thresholds["min_source_count"])
        ]
        eligible_targets = [
            int(c) for c in available_classes
            if int(class_counts[int(c)]) >= int(thresholds["min_target_count"])
        ]
        budget_filter_relaxed = False
        has_candidate_pair = any(int(s) != int(t) for s in eligible_sources for t in eligible_targets)
        if not has_candidate_pair:
            budget_filter_relaxed = True
            eligible_sources = [int(c) for c in available_classes]
            eligible_targets = [int(c) for c in available_classes]

        candidate_records = []
        for source_class in eligible_sources:
            for target_class in eligible_targets:
                if int(source_class) == int(target_class):
                    continue
                source_embeddings = class_full_embeddings[int(source_class)]
                pair_distance = torch.cdist(
                    class_attacker_embeddings[int(source_class)],
                    class_attacker_embeddings[int(target_class)],
                ).mean().item()
                record = self._probe_pair_record(
                    model,
                    source_embeddings,
                    class_attacker_centroids[int(target_class)],
                    source_class,
                    target_class,
                    attacker_ids,
                    args,
                    pair_distance,
                    class_counts[int(source_class)],
                    class_counts[int(target_class)],
                )
                candidate_records.append(record)

        if not candidate_records:
            raise ValueError("BadVFL target-aware pair selection could not find a valid source/target pair.")

        candidate_records.sort(
            key=lambda item: (
                -float(item["probe_score"]),
                -float(item["probe_target_pred_rate"]),
                -float(item["probe_target_logit_gain"]),
                float(item["pair_distance"]),
                -int(item["estimated_poison_count"]),
            )
        )
        best = candidate_records[0]
        diagnostics = {
            "strategy": "target_aware_budgeted_pair",
            "pair_distance": float(best["pair_distance"]),
            "probe_score": float(best["probe_score"]),
            "probe_target_logit_gain": float(best["probe_target_logit_gain"]),
            "probe_target_margin": float(best["probe_target_margin"]),
            "probe_target_prob": float(best["probe_target_prob"]),
            "probe_target_pred_rate": float(best["probe_target_pred_rate"]),
            "candidate_classes": [int(v) for v in available_classes],
            "class_counts": {str(k): int(v) for k, v in class_counts.items()},
            "budget_expected_per_class": float(thresholds["expected_per_class"]),
            "budget_min_target_count": int(thresholds["min_target_count"]),
            "budget_min_source_count": int(thresholds["min_source_count"]),
            "budget_min_poison_count": int(thresholds["min_poison_count"]),
            "budget_filter_relaxed": bool(budget_filter_relaxed),
            "eligible_target_classes": [int(v) for v in eligible_targets],
            "eligible_source_classes": [int(v) for v in eligible_sources],
            "candidate_pair_count": int(len(candidate_records)),
            "candidate_pairs_head": candidate_records[:10],
        }
        return int(best["source_class"]), int(best["target_class"]), diagnostics

    def _rank_probe_source_records(self, model, trn_x, inferred_labels, target_class, attacker_ids, args):
        inferred_list = [int(v) for v in inferred_labels.tolist()]
        available_sources = sorted(set(inferred_list) - {int(target_class)})
        if not available_sources:
            raise ValueError("BadVFL fixed-target probe selection could not find a source class.")

        classes_for_cache = sorted(set(available_sources + [int(target_class)]))
        (
            class_counts,
            class_full_embeddings,
            class_attacker_embeddings,
            class_attacker_centroids,
        ) = self._build_class_probe_cache(model, trn_x, inferred_list, classes_for_cache, attacker_ids, args)

        candidate_records = []
        for source_class in available_sources:
            pair_distance = torch.cdist(
                class_attacker_embeddings[int(source_class)],
                class_attacker_embeddings[int(target_class)],
            ).mean().item()
            record = self._probe_pair_record(
                model,
                class_full_embeddings[int(source_class)],
                class_attacker_centroids[int(target_class)],
                source_class,
                target_class,
                attacker_ids,
                args,
                pair_distance,
                class_counts[int(source_class)],
                class_counts[int(target_class)],
            )
            candidate_records.append(record)

        if not candidate_records:
            raise ValueError("BadVFL fixed-target probe selection could not build candidate source records.")

        candidate_records.sort(
            key=lambda item: (
                -float(item["probe_score"]),
                -float(item["probe_target_pred_rate"]),
                -float(item["probe_target_logit_gain"]),
                float(item["pair_distance"]),
                -int(item["estimated_poison_count"]),
            )
        )
        return available_sources, candidate_records

    def _select_probe_source_class(self, model, trn_x, inferred_labels, target_class, attacker_ids, args):
        available_sources, candidate_records = self._rank_probe_source_records(
            model, trn_x, inferred_labels, target_class, attacker_ids, args
        )
        best = candidate_records[0]
        return int(best["source_class"]), {
            "strategy": "fixed_target_probe",
            "target_class": int(target_class),
            "pair_distance": float(best["pair_distance"]),
            "probe_score": float(best["probe_score"]),
            "probe_target_logit_gain": float(best["probe_target_logit_gain"]),
            "probe_target_margin": float(best["probe_target_margin"]),
            "probe_target_prob": float(best["probe_target_prob"]),
            "probe_target_pred_rate": float(best["probe_target_pred_rate"]),
            "candidate_source_classes": [int(v) for v in available_sources],
            "candidate_pairs_head": candidate_records[:10],
        }

    def _select_probe_source_classes(self, model, trn_x, inferred_labels, target_class, attacker_ids, args, top_k):
        available_sources, candidate_records = self._rank_probe_source_records(
            model, trn_x, inferred_labels, target_class, attacker_ids, args
        )
        keep_count = max(1, min(int(top_k), len(candidate_records)))
        selected_records = candidate_records[:keep_count]
        selected_sources = [int(record["source_class"]) for record in selected_records]
        best = selected_records[0]
        return selected_sources, {
            "strategy": "fixed_target_probe_topk",
            "target_class": int(target_class),
            "source_classes": selected_sources,
            "probe_top_k": int(top_k),
            "selected_source_count": int(len(selected_sources)),
            "pair_distance": float(best["pair_distance"]),
            "probe_score": float(best["probe_score"]),
            "probe_target_logit_gain": float(best["probe_target_logit_gain"]),
            "probe_target_margin": float(best["probe_target_margin"]),
            "probe_target_prob": float(best["probe_target_prob"]),
            "probe_target_pred_rate": float(best["probe_target_pred_rate"]),
            "candidate_source_classes": [int(v) for v in available_sources],
            "selected_source_records": selected_records,
            "candidate_pairs_head": candidate_records[:10],
        }

    def _select_source_class(self, model, trn_x, inferred_labels, target_class, attacker_ids, args, target_scores):
        available_classes = sorted(set(int(v) for v in inferred_labels.tolist()) - {int(target_class)})
        if not available_classes:
            raise ValueError("BadVFL could not find any candidate source class.")

        if self.selection_mode == "random":
            return self.random_state.choice(available_classes), {
                "strategy": "legacy_random_source",
                "candidate_source_classes": [int(v) for v in available_classes],
            }

        target_ids = self._resolve_target_ids(inferred_labels, target_class, target_scores)

        sampled_target_ids = self._sample_indices(target_ids, self.class_pair_max_samples)
        target_embeddings = self._embed_subset_concat(model, trn_x, sampled_target_ids, attacker_ids, args.batch_size)

        best_source = None
        best_distance = None
        for source_class in available_classes:
            source_ids = [idx for idx, label in enumerate(inferred_labels.tolist()) if int(label) == int(source_class)]
            if not source_ids:
                continue
            sampled_source_ids = self._sample_indices(source_ids, self.class_pair_max_samples)
            source_embeddings = self._embed_subset_concat(model, trn_x, sampled_source_ids, attacker_ids, args.batch_size)
            class_distance = torch.cdist(source_embeddings, target_embeddings).mean().item()
            if best_distance is None or class_distance < best_distance:
                best_distance = class_distance
                best_source = int(source_class)

        if best_source is None:
            best_source = self.random_state.choice(available_classes)
        return best_source, {
            "strategy": "legacy_optimal_source",
            "pair_distance": None if best_distance is None else float(best_distance),
            "candidate_source_classes": [int(v) for v in available_classes],
            "target_class": int(target_class),
        }

    def _materialize_poison_samples(self, model, trn_x, inferred_labels, source_classes, target_class, surrogates, attacker_ids, args, target_scores):
        inferred_list = [int(v) for v in inferred_labels.tolist()]
        source_classes = self._normalize_source_classes(source_classes)
        if not source_classes:
            raise ValueError("BadVFL requires at least one source class.")
        source_ids_by_class = {
            int(source_class): [
                idx for idx, label in enumerate(inferred_list) if int(label) == int(source_class)
            ]
            for source_class in source_classes
        }
        nonempty_source_classes = [
            int(source_class) for source_class in source_classes
            if source_ids_by_class.get(int(source_class))
        ]
        source_ids = [
            idx
            for source_class in nonempty_source_classes
            for idx in source_ids_by_class[int(source_class)]
        ]
        target_ids = self._resolve_target_ids(inferred_labels, target_class, target_scores)
        target_pool_info = dict(self._last_target_pool_info)
        if not source_ids or not target_ids:
            raise ValueError("BadVFL could not build source/target pools from inferred labels.")

        if self.poison_count_override > 0:
            poison_count = min(int(self.poison_count_override), len(target_ids))
            poison_count_source = "override"
        else:
            poison_count = max(1, int(round(len(target_ids) * self.poison_ratio)))
            if self.budget_min_poison_count > 0 and poison_count < int(self.budget_min_poison_count):
                poison_count = int(self.budget_min_poison_count)
                poison_count_source = "ratio_budget_floor"
            else:
                poison_count_source = "ratio"
            poison_count = min(poison_count, len(target_ids))
        chosen_target_ids = self.random_state.sample(target_ids, poison_count)
        chosen_source_ids = []
        for offset in range(poison_count):
            source_class = nonempty_source_classes[offset % len(nonempty_source_classes)]
            chosen_source_ids.append(self.random_state.choice(source_ids_by_class[int(source_class)]))
        self.random_state.shuffle(chosen_source_ids)

        tabular_stats = self._compute_tabular_stats(trn_x, attacker_ids) if self.D == "BM" else {}
        target_embedding_map = self._embed_sample_map_by_attacker(
            model, trn_x, chosen_target_ids, attacker_ids, args.batch_size
        )
        target_embedding_centroids = {}
        for attacker in attacker_ids:
            values = list(target_embedding_map[int(attacker)].values())
            if values:
                target_embedding_centroids[int(attacker)] = torch.stack(values, dim=0).mean(dim=0).detach().cpu()
        poison_local_slices = {int(attacker): {} for attacker in attacker_ids}

        for target_id, source_id in zip(chosen_target_ids, chosen_source_ids):
            source_label = int(inferred_list[int(source_id)])
            source_tensor = trn_x[source_id]["data"].detach().clone().unsqueeze(0).to(args.device)
            x_list = _split_for_parties(source_tensor, args.P, args.D)

            for attacker in attacker_ids:
                target_embedding = target_embedding_map[int(attacker)].get(int(target_id))
                if args.D in ["CIFAR10", "CINIC10", "Imagenette"]:
                    x_list[attacker][0] = self._inject_image_trigger(
                        x_list[attacker][0],
                        model.bottommodels[attacker],
                        surrogates[attacker],
                        class_label=source_label,
                        target_label=int(target_class),
                        target_embedding=target_embedding,
                    )
                elif args.D == "BM":
                    x_list[attacker][0] = self._inject_tabular_trigger(
                        x_list[attacker][0],
                        model.bottommodels[attacker],
                        surrogates[attacker],
                        tabular_stats[int(attacker)],
                        class_label=source_label,
                        target_label=int(target_class),
                    )
                else:
                    raise RuntimeError(f"BadVFL does not support dataset {args.D!r}.")

                poison_local_slices[int(attacker)][str(int(target_id))] = x_list[attacker][0].detach().cpu()

        poison_diagnostics = {
            "source_pool_size": int(len(source_ids)),
            "source_classes": [int(v) for v in source_classes],
            "nonempty_source_classes": [int(v) for v in nonempty_source_classes],
            "source_pool_size_by_class": {
                str(int(source_class)): int(len(source_ids_by_class.get(int(source_class), [])))
                for source_class in source_classes
            },
            "target_pool_size": int(len(target_ids)),
            "target_pool_resolution": target_pool_info,
            "min_target_pool": int(self.min_target_pool),
            "target_pool_fallback": self.target_pool_fallback,
            "poisoned_target_count": int(poison_count),
            "poison_count_source": poison_count_source,
            "poison_count_override": int(self.poison_count_override),
            "budget_min_poison_count": int(self.budget_min_poison_count),
            "chosen_source_count": int(len(chosen_source_ids)),
        }
        return chosen_target_ids, chosen_source_ids, poison_local_slices, tabular_stats, target_embedding_centroids, poison_diagnostics

    def _resolve_target_ids(self, inferred_labels, target_class, target_scores):
        target_ids = [idx for idx, label in enumerate(inferred_labels.tolist()) if int(label) == int(target_class)]
        info = {
            "target_class": int(target_class),
            "inferred_target_count": int(len(target_ids)),
            "requested_min_target_pool": int(self.min_target_pool),
            "effective_min_target_pool": 0,
            "target_pool_fallback": self.target_pool_fallback,
            "fallback_added_count": 0,
            "fallback_reason": None,
            "target_pool_size": int(len(target_ids)),
        }

        if target_scores is not None:
            total_count = int(target_scores.numel())
        else:
            total_count = int(len(inferred_labels))
        effective_min = self._effective_min_target_pool(total_count)
        info["effective_min_target_pool"] = int(effective_min)

        if target_ids and (effective_min <= len(target_ids) or self.target_pool_fallback == "none"):
            self._last_target_pool_info = info
            return target_ids

        if target_scores is None:
            self._last_target_pool_info = info
            raise ValueError(f"BadVFL could not resolve target ids for class {target_class}.")

        if self.target_pool_fallback == "none":
            self._last_target_pool_info = info
            if target_ids:
                return target_ids
            raise ValueError(
                f"BadVFL target class {target_class} has no inferred target ids and fallback is disabled."
            )

        scores = target_scores.detach().cpu()
        if effective_min <= 0:
            effective_min = max(1, min(int(self.class_pair_max_samples), int(scores.numel())))
        effective_min = max(1, min(int(effective_min), int(scores.numel())))

        merged = [int(v) for v in target_ids]
        seen = set(merged)
        ranked_ids = torch.argsort(scores, descending=True).tolist()
        for idx in ranked_ids:
            idx = int(idx)
            if idx in seen:
                continue
            merged.append(idx)
            seen.add(idx)
            if len(merged) >= effective_min:
                break

        info["fallback_added_count"] = int(len(merged) - len(target_ids))
        info["fallback_reason"] = (
            "empty_inferred_target_pool" if not target_ids else "below_effective_min_target_pool"
        )
        info["target_pool_size"] = int(len(merged))
        self._last_target_pool_info = info
        print(
            "[BadVFL] target pool fallback | "
            f"class={target_class} | inferred={len(target_ids)} | "
            f"effective_min={effective_min} | added={info['fallback_added_count']} | "
            f"pool={len(merged)}"
        )
        return merged

    def _effective_min_target_pool(self, total_count):
        desired = int(self.min_target_pool)
        if self.poison_count_override > 0:
            desired = max(desired, int(self.poison_count_override))
        if self.budget_min_poison_count > 0:
            ratio = max(float(self.poison_ratio), 1e-12)
            desired = max(desired, int(np.ceil(float(self.budget_min_poison_count) / ratio)))
        if desired <= 0:
            return 0
        return min(int(desired), int(total_count))

    def _compute_tabular_stats(self, trn_x, attacker_ids):
        all_x = torch.stack([entry["data"] for entry in trn_x], dim=0)
        x_list = _split_for_parties(all_x, self.P, self.D)
        stats = {}
        for attacker in attacker_ids:
            stats[int(attacker)] = {
                "mean": x_list[attacker].mean(dim=0).detach().cpu(),
                "std": x_list[attacker].std(dim=0, unbiased=False).detach().cpu().clamp_min(1e-5),
            }
        return stats

    def _embed_subset_concat(self, model, trn_x, sample_ids, attacker_ids, batch_size):
        embeddings = []
        with torch.no_grad():
            for start in range(0, len(sample_ids), batch_size):
                batch_ids = sample_ids[start:start + batch_size]
                batch = torch.stack([trn_x[idx]["data"] for idx in batch_ids], dim=0).to(self.device)
                x_list = _split_for_parties(batch, self.P, self.D)
                per_attacker = [
                    model.bottommodels[int(attacker)](x_list[int(attacker)]).detach().cpu()
                    for attacker in attacker_ids
                ]
                embeddings.append(torch.cat(per_attacker, dim=1))
        return torch.cat(embeddings, dim=0)

    def _embed_sample_map_by_attacker(self, model, trn_x, sample_ids, attacker_ids, batch_size):
        embedding_map = {int(attacker): {} for attacker in attacker_ids}
        with torch.no_grad():
            for start in range(0, len(sample_ids), batch_size):
                batch_ids = [int(v) for v in sample_ids[start:start + batch_size]]
                batch = torch.stack([trn_x[idx]["data"] for idx in batch_ids], dim=0).to(self.device)
                x_list = _split_for_parties(batch, self.P, self.D)
                for attacker in attacker_ids:
                    attacker = int(attacker)
                    embeddings = model.bottommodels[attacker](x_list[attacker]).detach().cpu()
                    for offset, sample_id in enumerate(batch_ids):
                        embedding_map[attacker][int(sample_id)] = embeddings[offset]
        return embedding_map

    def _payload_value_for_attacker(self, mapping, attacker):
        if not isinstance(mapping, dict):
            return None
        attacker = int(attacker)
        if attacker in mapping:
            return mapping[attacker]
        return mapping.get(str(attacker))

    def _normalize_source_classes(self, source_class):
        if source_class is None:
            return []
        if torch.is_tensor(source_class):
            raw_values = source_class.detach().cpu().flatten().tolist()
        elif isinstance(source_class, np.ndarray):
            raw_values = source_class.flatten().tolist()
        elif isinstance(source_class, str):
            if not source_class.strip():
                return []
            raw_values = [part.strip() for part in source_class.split(",") if part.strip()]
        elif isinstance(source_class, (list, tuple, set)):
            raw_values = list(source_class)
        else:
            raw_values = [source_class]

        normalized = []
        seen = set()
        for value in raw_values:
            class_id = int(value)
            if class_id in seen:
                continue
            normalized.append(class_id)
            seen.add(class_id)
        return normalized

    def _should_poison_eval_sample(self, label, source_class):
        if self.eval_scope == "all" or source_class is None:
            return True
        if self.eval_scope != "source":
            raise ValueError(f"Unsupported BadVFL eval scope: {self.eval_scope!r}")
        source_classes = self._normalize_source_classes(source_class)
        if not source_classes:
            return True
        return int(label) in set(source_classes)

    def _inject_image_trigger(self, local_tensor, bottom_model, surrogate, class_label=None, target_label=None, target_embedding=None):
        local = local_tensor.detach().clone().to(self.device)
        if local.dim() != 3:
            raise ValueError("BadVFL image trigger expects a single local image slice.")

        if self.trigger_objective == "saliency_add":
            target_for_loss = int(class_label) if class_label is not None else None
        else:
            target_for_loss = int(target_label) if target_label is not None else None
        if target_for_loss is None:
            with torch.no_grad():
                target_for_loss = surrogate(bottom_model(local.unsqueeze(0))).argmax(dim=1).item() if class_label is None else int(class_label)

        grad = self._image_trigger_gradient(
            local,
            bottom_model,
            surrogate,
            target_for_loss,
            target_embedding,
        )

        saliency = grad.abs().mean(dim=0)
        window_h = min(self.window_size, saliency.size(0))
        window_w = min(self.window_size, saliency.size(1))
        top, left = self._best_window_from_map(saliency, window_h, window_w)
        mask = torch.zeros_like(local)
        mask[:, top:top + window_h, left:left + window_w] = 1.0

        if self.trigger_objective == "saliency_add":
            triggered = local + self.trigger_strength * mask
        elif self.trigger_objective == "targeted_fgsm":
            triggered = local - self.trigger_strength * grad.sign() * mask
        elif self.trigger_objective in {"targeted_embedding", "targeted_toplogit"}:
            triggered = self._optimize_image_trigger_patch(
                local,
                mask,
                bottom_model,
                surrogate,
                target_for_loss,
                target_embedding,
            )
        else:
            raise ValueError(f"Unsupported BadVFL trigger objective: {self.trigger_objective!r}")

        return self._clip_image_tensor(triggered.detach())

    def _inject_image_trigger_batch(
        self,
        local_batch,
        bottom_model,
        surrogate,
        target_label,
        target_embedding=None,
    ):
        local = local_batch.detach().clone().to(self.device)
        if local.dim() != 4:
            raise ValueError(
                "Batched BadVFL image trigger expects (B,C,H,W) local slices."
            )
        target_labels = torch.full(
            (local.size(0),),
            int(target_label),
            device=self.device,
            dtype=torch.long,
        )
        grad = self._image_trigger_gradient_batch(
            local,
            bottom_model,
            surrogate,
            target_labels,
            target_embedding,
        )
        mask = self._batched_saliency_window_mask(grad)

        if self.trigger_objective == "saliency_add":
            triggered = local + self.trigger_strength * mask
        elif self.trigger_objective == "targeted_fgsm":
            triggered = local - self.trigger_strength * grad.sign() * mask
        elif self.trigger_objective in {
            "targeted_embedding",
            "targeted_toplogit",
        }:
            triggered = self._optimize_image_trigger_patch_batch(
                local,
                mask,
                bottom_model,
                surrogate,
                target_labels,
                target_embedding,
            )
        else:
            raise ValueError(
                f"Unsupported BadVFL trigger objective: {self.trigger_objective!r}"
            )
        return self._clip_image_tensor(triggered.detach())

    def _batched_saliency_window_mask(self, grad):
        saliency = grad.abs().mean(dim=1, keepdim=True)
        window_h = min(self.window_size, int(saliency.size(2)))
        window_w = min(self.window_size, int(saliency.size(3)))
        window_scores = F.avg_pool2d(
            saliency,
            kernel_size=(window_h, window_w),
            stride=1,
        )
        flat_index = window_scores.flatten(1).argmax(dim=1)
        score_width = int(window_scores.size(3))
        tops = torch.div(flat_index, score_width, rounding_mode="floor")
        lefts = flat_index.remainder(score_width)
        row_index = torch.arange(
            grad.size(2), device=grad.device
        ).view(1, 1, -1, 1)
        column_index = torch.arange(
            grad.size(3), device=grad.device
        ).view(1, 1, 1, -1)
        top = tops.view(-1, 1, 1, 1)
        left = lefts.view(-1, 1, 1, 1)
        spatial_mask = (
            (row_index >= top)
            & (row_index < top + window_h)
            & (column_index >= left)
            & (column_index < left + window_w)
        )
        return spatial_mask.expand(-1, grad.size(1), -1, -1).to(
            dtype=grad.dtype
        )

    def _inject_tabular_trigger(self, local_tensor, bottom_model, surrogate, stats, class_label=None, target_label=None):
        local = local_tensor.detach().clone().to(self.device)
        flat = local.flatten()

        if self.trigger_objective == "saliency_add":
            target_for_loss = int(class_label) if class_label is not None else None
        else:
            target_for_loss = int(target_label) if target_label is not None else None
        if target_for_loss is None:
            with torch.no_grad():
                target_for_loss = surrogate(bottom_model(local.unsqueeze(0))).argmax(dim=1).item() if class_label is None else int(class_label)

        with torch.enable_grad():
            x = local.unsqueeze(0).clone().detach().requires_grad_(True)
            embedding = bottom_model(x)
            loss = self._targeted_trigger_loss(embedding, surrogate, target_for_loss, target_embedding=None)
            grad = torch.autograd.grad(loss, x)[0].detach()[0].flatten()

        feature_count = grad.numel()
        trigger_count = max(1, int(round(feature_count * self.tabular_trigger_fraction)))
        trigger_count = min(trigger_count, feature_count)
        top_indices = torch.topk(grad.abs(), trigger_count).indices

        mean = stats["mean"].to(self.device).flatten()
        std = stats["std"].to(self.device).flatten().clamp_min(1e-5)
        if self.trigger_objective in {"targeted_fgsm", "targeted_embedding", "targeted_toplogit"}:
            signs = -torch.sign(grad[top_indices])
        else:
            signs = torch.sign(grad[top_indices])
        signs[signs == 0] = 1
        flat[top_indices] = mean[top_indices] + signs * self.tabular_trigger_std_mult * std[top_indices]
        return flat.view_as(local).detach()

    def _image_trigger_gradient(self, local, bottom_model, surrogate, target_label, target_embedding=None):
        with torch.enable_grad():
            x = local.unsqueeze(0).clone().detach().requires_grad_(True)
            embedding = bottom_model(x)
            loss = self._targeted_trigger_loss(embedding, surrogate, target_label, target_embedding)
            return torch.autograd.grad(loss, x)[0].detach()[0]

    def _image_trigger_gradient_batch(
        self,
        local,
        bottom_model,
        surrogate,
        target_labels,
        target_embedding=None,
    ):
        with torch.enable_grad():
            x = local.clone().detach().requires_grad_(True)
            embedding = bottom_model(x)
            losses = self._targeted_trigger_losses(
                embedding,
                surrogate,
                target_labels,
                target_embedding,
            )
            return torch.autograd.grad(losses.sum(), x)[0].detach()

    def _targeted_trigger_loss(self, embedding, surrogate, target_label, target_embedding=None):
        target = torch.full((embedding.size(0),), int(target_label), device=self.device, dtype=torch.long)
        logits = surrogate(embedding)
        loss = F.cross_entropy(logits, target)
        if self.trigger_objective == "targeted_embedding" and target_embedding is not None:
            target_embedding = target_embedding.to(self.device).view_as(embedding)
            emb_loss = F.mse_loss(embedding, target_embedding)
            loss = emb_loss + self.target_loss_weight * loss
        elif self.trigger_objective == "targeted_toplogit":
            target_idx = int(target_label)
            if target_idx < 0 or target_idx >= int(logits.size(1)):
                raise ValueError(f"BadVFL targeted_toplogit target class {target_idx} is out of range.")
            target_logit = logits[:, target_idx]
            if logits.size(1) > 1:
                other_logits = logits.clone()
                other_logits[:, target_idx] = -torch.inf
                margin = target_logit - other_logits.max(dim=1).values
                loss = loss - self.target_loss_weight * margin.mean()
            else:
                loss = loss - self.target_loss_weight * target_logit.mean()
        return loss

    def _targeted_trigger_losses(
        self,
        embedding,
        surrogate,
        target_labels,
        target_embedding=None,
    ):
        target = torch.as_tensor(
            target_labels,
            device=self.device,
            dtype=torch.long,
        ).reshape(-1)
        if target.numel() == 1 and embedding.size(0) != 1:
            target = target.expand(embedding.size(0))
        if target.numel() != embedding.size(0):
            raise ValueError(
                "BadVFL target-label count must match the trigger batch size."
            )
        logits = surrogate(embedding)
        losses = F.cross_entropy(logits, target, reduction="none")
        if self.trigger_objective == "targeted_embedding" and target_embedding is not None:
            target_tensor = torch.as_tensor(
                target_embedding,
                device=self.device,
                dtype=embedding.dtype,
            )
            if target_tensor.ndim == 1:
                target_tensor = target_tensor.unsqueeze(0)
            if target_tensor.size(0) == 1 and embedding.size(0) != 1:
                target_tensor = target_tensor.expand(
                    embedding.size(0), *target_tensor.shape[1:]
                )
            target_tensor = target_tensor.reshape_as(embedding)
            embedding_losses = F.mse_loss(
                embedding,
                target_tensor,
                reduction="none",
            ).flatten(1).mean(dim=1)
            losses = embedding_losses + self.target_loss_weight * losses
        elif self.trigger_objective == "targeted_toplogit":
            if torch.any(target < 0) or torch.any(target >= logits.size(1)):
                raise ValueError(
                    "BadVFL targeted_toplogit target class is out of range."
                )
            target_logit = logits.gather(1, target.view(-1, 1)).squeeze(1)
            if logits.size(1) > 1:
                other_logits = logits.clone()
                other_logits.scatter_(1, target.view(-1, 1), -torch.inf)
                margin = target_logit - other_logits.max(dim=1).values
                losses = losses - self.target_loss_weight * margin
            else:
                losses = losses - self.target_loss_weight * target_logit
        return losses

    def _optimize_image_trigger_patch(self, local, mask, bottom_model, surrogate, target_label, target_embedding=None):
        if target_embedding is None and self.trigger_objective != "targeted_toplogit":
            return local - self.trigger_strength * self._image_trigger_gradient(
                local, bottom_model, surrogate, target_label, target_embedding=None
            ).sign() * mask

        triggered = local.clone().detach()
        lower = local - self.trigger_strength
        upper = local + self.trigger_strength
        steps = max(1, int(self.trigger_steps))
        lr = float(self.trigger_lr)
        for _ in range(steps):
            with torch.enable_grad():
                x = triggered.unsqueeze(0).clone().detach().requires_grad_(True)
                embedding = bottom_model(x)
                loss = self._targeted_trigger_loss(embedding, surrogate, target_label, target_embedding)
                grad = torch.autograd.grad(loss, x)[0].detach()[0]
            triggered = triggered - lr * grad.sign() * mask
            triggered = torch.max(torch.min(triggered, upper), lower)
            triggered = local * (1.0 - mask) + triggered * mask
            triggered = self._clip_image_tensor(triggered)
        return triggered.detach()

    def _optimize_image_trigger_patch_batch(
        self,
        local,
        mask,
        bottom_model,
        surrogate,
        target_labels,
        target_embedding=None,
    ):
        if (
            target_embedding is None
            and self.trigger_objective != "targeted_toplogit"
        ):
            grad = self._image_trigger_gradient_batch(
                local,
                bottom_model,
                surrogate,
                target_labels,
                target_embedding=None,
            )
            return local - self.trigger_strength * grad.sign() * mask

        triggered = local.clone().detach()
        lower = local - self.trigger_strength
        upper = local + self.trigger_strength
        steps = max(1, int(self.trigger_steps))
        lr = float(self.trigger_lr)
        for _ in range(steps):
            grad = self._image_trigger_gradient_batch(
                triggered,
                bottom_model,
                surrogate,
                target_labels,
                target_embedding,
            )
            triggered = triggered - lr * grad.sign() * mask
            triggered = torch.max(torch.min(triggered, upper), lower)
            triggered = local * (1.0 - mask) + triggered * mask
            triggered = self._clip_image_tensor(triggered)
        return triggered.detach()

    def _clip_image_tensor(self, tensor):
        bounds = self._image_value_bounds(tensor)
        if bounds is None:
            return tensor
        lower, upper = bounds
        return torch.max(torch.min(tensor, upper), lower)

    def _image_value_bounds(self, tensor):
        if self.D == "CIFAR10":
            mean = [0.49139968, 0.48215827, 0.44653124]
            std = [0.24703233, 0.24348505, 0.26158768]
        elif self.D == "CINIC10":
            mean = [0.47889522, 0.47227842, 0.43047404]
            std = [0.24205776, 0.23828046, 0.25874835]
        elif self.D == "Imagenette":
            mean = [0.485, 0.456, 0.406]
            std = [0.229, 0.224, 0.225]
        else:
            return None
        mean = torch.tensor(mean, device=tensor.device, dtype=tensor.dtype).view(-1, 1, 1)
        std = torch.tensor(std, device=tensor.device, dtype=tensor.dtype).view(-1, 1, 1)
        return (0.0 - mean) / std, (1.0 - mean) / std

    def _best_window_from_map(self, saliency, window_h, window_w):
        best_score = None
        best_top = 0
        best_left = 0
        for top in range(0, saliency.size(0) - window_h + 1):
            for left in range(0, saliency.size(1) - window_w + 1):
                score = saliency[top:top + window_h, left:left + window_w].mean().item()
                if best_score is None or score > best_score:
                    best_score = score
                    best_top = top
                    best_left = left
        return best_top, best_left

    def _dataset_to_prepared(self, dataset):
        prepared_x = []
        labels = []
        for idx in range(len(dataset)):
            item = dataset[idx]
            if len(item) == 3:
                x, y, sample_id = item
            else:
                x, y = item
                sample_id = idx
            prepared_x.append({"id": int(sample_id), "data": x.detach().clone()})
            labels.append(int(y))
        return prepared_x, labels

    def _build_dataset(self, prepared_x, labels, args):
        if args.D == "CIFAR10":
            return data.CIFAR10(prepared_x, labels)
        if args.D == "CINIC10":
            return data.CINIC10(prepared_x, labels)
        if args.D == "Imagenette":
            return data.Imagenette(prepared_x, labels)
        if args.D == "BM":
            return data.BankMarketing(prepared_x, labels, return_id=True)
        raise RuntimeError(f"BadVFL does not support dataset {args.D!r}.")

    def _merge_party_slices(self, x_list, dataset_name):
        if dataset_name in ["CIFAR10", "CINIC10", "Imagenette"]:
            return torch.cat(x_list, dim=2)[0]
        if dataset_name == "BM":
            return torch.cat(x_list, dim=1)[0]
        raise RuntimeError(f"BadVFL does not support dataset {dataset_name!r}.")

    def _merge_party_batch(self, x_list, dataset_name):
        if dataset_name in ["CIFAR10", "CINIC10", "Imagenette"]:
            return torch.cat(x_list, dim=2)
        if dataset_name == "BM":
            return torch.cat(x_list, dim=1)
        raise RuntimeError(f"BadVFL does not support dataset {dataset_name!r}.")

    def _sample_indices(self, indices, max_count):
        if len(indices) <= max_count:
            return list(indices)
        return self.random_state.sample(list(indices), max_count)

    def _normalize_batch_ids(self, id_in):
        if torch.is_tensor(id_in):
            return [int(v) for v in id_in.detach().cpu().tolist()]
        return [int(v) for v in id_in]


BadVFL_attack = _BadVFLAttackV2
