import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.resnet import BasicBlock                      
import torchvision.models

def set_seed(seed=500):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)                 
set_seed(42)                                                 

def weights_init(m):
    if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                                           
        nn.init.kaiming_uniform_(m.weight,nonlinearity='relu')
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def _resolve_image_bottom_arch(args):
    arch = getattr(args, "image_bottom_arch", "auto")
    if arch != "auto":
        return arch
    if getattr(args, "D", None) == "Imagenette":
        return "resnet18"
    if int(getattr(args, "P", 2)) > 8:
        return "resnet18"
    return "minigooglenet"


def _build_image_bottom_model(args):
    arch = _resolve_image_bottom_arch(args)
    if arch == "minigooglenet":
        return MiniGoogLeNetBottom(args)
    if arch == "resnet18":
        return ResNet18Bottom(args)
    if arch == "vgg16":
        return VGG16Bottom(args)
    if arch == "vgg19":
        return VGG19Bottom(args)
    raise ValueError(f"Unsupported image bottom architecture: {arch}")


def _validate_image_partition_geometry(args):
    if getattr(args, "D", None) not in ["CIFAR10", "CINIC10", "Imagenette"]:
        return
    image_h = 160 if getattr(args, "D", None) == "Imagenette" else 32
    stripe_h = image_h // int(getattr(args, "P", 2))
    arch = _resolve_image_bottom_arch(args)
    if arch == "minigooglenet" and stripe_h < 4:
        raise ValueError(
            "MiniGoogLeNetBottom is incompatible with the current image split: "
            f"P={args.P} gives stripe height {stripe_h}, but this backbone needs at least 4. "
            "Use --image_bottom_arch resnet18 (or vgg16/vgg19) for high-party image tests."
        )


def _resolve_top_model_arch(args):
    arch = getattr(args, "top_model_arch", "legacy")
    if arch in [None, ""]:
        arch = "legacy"
    if arch not in {"legacy", "ubd_bn"}:
        raise ValueError(f"Unsupported top model architecture: {arch}")
    return arch


def _build_top_model(args):
    arch = _resolve_top_model_arch(args)
    if arch == "legacy":
        return TopModel(args)
    if arch == "ubd_bn":
        return TopModelUBDBN(args)
    raise ValueError(f"Unsupported top model architecture: {arch}")


def make_party_dropout_mask(batch_size, num_parties, active_party, drop_probability,
                            mode="independent", device=None):
                                                                                
    batch_size = int(batch_size)
    num_parties = int(num_parties)
    active_party = int(active_party)
    drop_probability = float(drop_probability)
    if batch_size < 0 or num_parties < 2:
        raise ValueError("party dropout requires batch_size >= 0 and num_parties >= 2")
    if active_party < 0 or active_party >= num_parties:
        raise ValueError(f"active_party={active_party} is outside [0, {num_parties})")
    if not 0.0 <= drop_probability <= 1.0:
        raise ValueError("party dropout probability must be between 0 and 1")
    if mode not in {"independent", "single"}:
        raise ValueError(f"unsupported party dropout mode: {mode}")

    keep = torch.ones((batch_size, num_parties), dtype=torch.bool, device=device)
    if drop_probability == 0.0 or batch_size == 0:
        return keep

    passive = [party for party in range(num_parties) if party != active_party]
    if mode == "independent":
        drop = torch.rand((batch_size, len(passive)), device=device) < drop_probability
        keep[:, passive] = ~drop
    else:
        should_drop = torch.rand((batch_size,), device=device) < drop_probability
        selected = torch.randint(len(passive), (batch_size,), device=device)
        selected_party = torch.as_tensor(passive, dtype=torch.long, device=device)[selected]
        keep[torch.arange(batch_size, device=device)[should_drop], selected_party[should_drop]] = False
    return keep


def apply_party_dropout(embedding, num_parties, embedding_dim, active_party,
                        drop_probability=0.0, mode="independent", training=True,
                        return_mask=False):
                                                                                   
    drop_probability = float(drop_probability)
    if not training or drop_probability == 0.0:
        if return_mask:
            keep = torch.ones(
                (embedding.shape[0], int(num_parties)),
                dtype=torch.bool,
                device=embedding.device,
            )
            return embedding, keep
        return embedding
    if embedding.ndim != 2:
        raise ValueError("party dropout expects a concatenated (batch, features) tensor")
    num_parties = int(num_parties)
    embedding_dim = int(embedding_dim)
    if embedding.shape[1] != num_parties * embedding_dim:
        raise ValueError(
            "concatenated embedding width does not match num_parties * embedding_dim"
        )
    keep = make_party_dropout_mask(
        embedding.shape[0], num_parties, active_party, drop_probability,
        mode=mode, device=embedding.device,
    )
    top_input = embedding * keep.repeat_interleave(embedding_dim, dim=1).to(embedding.dtype)
    if return_mask:
        return top_input, keep
    return top_input

class simpleCNN(nn.Module):
    def __init__(self,args=None):
        super(simpleCNN,self).__init__()
        self.multies = args.P
        self.device = args.device

        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.batchnorm = nn.BatchNorm1d(int(4096/self.multies))
        self.fully = nn.Linear(int(4096/self.multies),args.bottomModel_output_dim)
        
        self.apply(weights_init)
    
    def forward(self,x):
        x = x.to(device = self.device)

        x = F.relu(self.conv1(x)) 
        x = self.max_pool(F.relu(self.conv2(x)))
        x = F.relu(self.conv3(x)) 
        x = self.max_pool(F.relu(self.conv4(x))) 

        x = x.view(x.shape[0],-1)
        x = self.batchnorm(x)
                                   
        x = self.fully(F.relu(x, inplace=False))

        return x

class VGG19Bottom(nn.Module):
                                                                              

                
                 
                                                                              
                                                                                 
                                                                             
                                                      
                                                                                 
                                                             
       
    def __init__(self, args):
        super().__init__()
        self.device = args.device
                                                            
        self.features = nn.Sequential(
                                    
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d(2, ceil_mode=True),
                                     
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d(2, ceil_mode=True),
                                     
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.MaxPool2d(2, ceil_mode=True),
                                     
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.MaxPool2d(2, ceil_mode=True),
                                      
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
        )

                                                 
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

                                                          
        self.classifier = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(True), nn.Dropout(),
            nn.Linear(256, 256), nn.ReLU(True), nn.Dropout(),
            nn.BatchNorm1d(256),
            nn.Linear(256, args.bottomModel_output_dim)
        )
        self.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        x = self.features(x)
        x = self.gap(x)                          
        x = x.flatten(1)                   
        return self.classifier(x)

class VGG16Bottom(nn.Module):
                                                                            

                
                 
                                                       
                                                                                
                                                  
                                                            
       
    def __init__(self, args):
        super().__init__()
        self.device = args.device

                                       
        self.features = nn.Sequential(
                                    
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d(2, ceil_mode=True),

                                     
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d(2, ceil_mode=True),

                                                   
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.MaxPool2d(2, ceil_mode=True),

                                                   
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.MaxPool2d(2, ceil_mode=True),

                                                    
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
        )

        self.gap = nn.AdaptiveAvgPool2d((1, 1))               

        self.classifier = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(True), nn.Dropout(),
            nn.Linear(256, 128), nn.ReLU(True), nn.Dropout(),
            nn.BatchNorm1d(128),
            nn.Linear(128, args.bottomModel_output_dim)
        )
        self.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        x = self.features(x)
        x = self.gap(x)
        x = x.flatten(1)              
        return self.classifier(x)

class ResNet18Bottom(nn.Module):
                                                                     

                
                 
                                        
                                                           
                                        
                                                                        
       
    def __init__(self, args):
        super().__init__()
        self.device = args.device
        self.in_channels = 64                                     

                        
        self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(64)
        self.relu  = nn.ReLU(inplace=True)

                                   
                                                        
        cfg = [( 64, 2, 1),
               (128, 2, (2,1)),                           
               (256, 2, (2,1)),
               (512, 2, (2,1))]

        layers = []
        for out_c, num_blk, stride in cfg:
            layers.append(self._make_layer(out_c, num_blk, stride))
        self.features = nn.Sequential(*layers)

                        
        self.gap = nn.AdaptiveAvgPool2d((1,1))                     
        self.classifier = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(True), nn.Dropout(),
            nn.Linear(256, 128), nn.ReLU(True), nn.Dropout(),
            nn.BatchNorm1d(128),
            nn.Linear(128, args.bottomModel_output_dim)
        )
        self.to(self.device)

                                                       
    def _make_layer(self, out_c, blocks, first_stride):
                                                                    
        strides = [first_stride] + [1]*(blocks-1)
        layers  = []
        for stride in strides:
            downsample = None
            if stride != 1 or self.in_channels != out_c:
                downsample = nn.Sequential(
                    nn.Conv2d(self.in_channels, out_c, 1,
                              stride=stride, bias=False),
                    nn.BatchNorm2d(out_c)
                )
            layers.append(BasicBlock(self.in_channels,
                                     out_c,
                                     stride=stride,
                                     downsample=downsample))
            self.in_channels = out_c
        return nn.Sequential(*layers)

                                               
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.features(x)
        x = self.gap(x).flatten(1)              
        return self.classifier(x)

'''
 mini-GoogLeNet
'''   
                                                    
                                           
                                                                          
                                                                      
                                                    

class _BasicConv(nn.Module):
                                              
    def __init__(self, in_c, out_c, **kw):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, bias=False, **kw)
        self.bn   = nn.BatchNorm2d(out_c, eps=0.001)
        self.relu = nn.ReLU(inplace=True)
    def forward(self,x):
        return self.relu(self.bn(self.conv(x)))

class _MiniInception(nn.Module):
                                                                       
    def __init__(self, in_c, ch1, ch3red, ch3, pool_proj):
        super().__init__()
        self.b1 = _BasicConv(in_c, ch1, kernel_size=1)
        self.b2 = nn.Sequential(
            _BasicConv(in_c, ch3red, kernel_size=1),
            _BasicConv(ch3red, ch3,   kernel_size=3, padding=1)
        )
        self.b3 = nn.Sequential(
            nn.MaxPool2d(3, stride=1, padding=1),
            _BasicConv(in_c, pool_proj, kernel_size=1)
        )
    def forward(self,x):
        return torch.cat([self.b1(x), self.b2(x), self.b3(x)], 1)

class MiniGoogLeNetBottom(nn.Module):
                                                                      

                                                                  
                                                          
                                                                      
       
    def __init__(self, args):
        super().__init__()
        self.device = args.device

                        
        self.stem = nn.Sequential(
            _BasicConv(3,   96, kernel_size=3, padding=1),          
            _BasicConv(96,  96, kernel_size=3, padding=1),          
            _BasicConv(96,  96, kernel_size=3, padding=1)           
        )

                                                                   
        self.in3a = _MiniInception(96,  32,  48,  64, 16)                      
        self.in3b = _MiniInception(112, 32,  48,  64, 16)            
        self.pool1 = nn.MaxPool2d(kernel_size=(2,1), stride=(2,1))                 

        self.in4a = _MiniInception(112, 64,  64,  96, 32)                      
        self.in4b = _MiniInception(192, 64,  64,  96, 32)            
        self.pool2 = nn.MaxPool2d(kernel_size=(2,1), stride=(2,1))

                             
        self.conv_tail = _BasicConv(192, 192, kernel_size=3, padding=1)

                        
        self.gap = nn.AdaptiveAvgPool2d((1,1))
        self.classifier = nn.Sequential(
            nn.Linear(192, 128), nn.ReLU(True), nn.Dropout(),
            nn.Linear(128, 64),  nn.ReLU(True), nn.Dropout(),
            nn.BatchNorm1d(64),
            nn.Linear(64, args.bottomModel_output_dim)
        )
        self.to(self.device)

    def forward(self, x: torch.Tensor):
        x = x.to(self.device)
        x = self.stem(x)
        x = self.pool1(self.in3b(self.in3a(x)))
        x = self.pool2(self.in4b(self.in4a(x)))
        x = self.conv_tail(x)
        x = self.gap(x).flatten(1)
        return self.classifier(x)

                                 
                                                                 
                            
                           
                                   
                                                
                                 
                        
                              
                                                      
           
                           
                            

class BottomModelBM(nn.Module):
                                                                         
    def __init__(self, in_dim: int, embed_dim: int, args):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512, bias=True),
            nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.1),
            
            nn.Linear(512, 256,  bias=True),
            nn.BatchNorm1d(256),  nn.ReLU(), nn.Dropout(0.1),
            
            nn.Linear(256, 128,  bias=True),
            nn.BatchNorm1d(128),  nn.ReLU(), nn.Dropout(0.1),

            nn.Linear(128, 64,  bias=True),
            nn.BatchNorm1d(64),  nn.ReLU(), nn.Dropout(0.1),

            nn.Linear(64, embed_dim)                             
        )
        self.device = args.device
        self.to(self.device)

    def forward(self, x):
        return self.net(x.to(self.device))
    
    
class BottomFCN_NUS(nn.Module):
       
                                                    
                                                                    
                                                       
       
    def __init__(self, in_dim: int, out_dim: int = 128, p_dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 1024, bias=True), nn.ReLU(), nn.Dropout(p_dropout),
            nn.Linear(1024, 512, bias=True),    nn.ReLU(), nn.Dropout(p_dropout),
            nn.Linear(512, 256, bias=True),     nn.ReLU(), nn.Dropout(p_dropout),
            nn.Linear(256, 128, bias=True),     nn.ReLU(), nn.Dropout(p_dropout),
            nn.Linear(128, out_dim)                                        
        )

    def forward(self, x):
        return self.net(x)

                            
                                    
                                         
        
                                                           
                                                      
                                                             
                                                                    
        
                                  
                                   
                                     

                          
                                  
        
                         
                                            
                                                                         
                            
                  
    
class TopModel(nn.Module):
                                                 

                                                    
                                                          
       
    def __init__(self, args):
        super().__init__()
        input_dim = args.P * args.bottomModel_output_dim            

        self.fc1   = nn.Linear(input_dim, input_dim)
        self.fc2   = nn.Linear(input_dim, input_dim // 2)
        self.out   = nn.Linear(input_dim // 2, args.num_class)

        self.apply(weights_init)                   
        self.device = args.device
        self.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)                           
        x = F.relu(self.fc1(x.flatten(1)))                        
        x = F.dropout(F.relu(self.fc2(x)), p=0.1, training=self.training)
        return self.out(x)


class TopModelUBDBN(nn.Module):
                                                      

                                                                               
                                                                          
       

    def __init__(self, args):
        super().__init__()
        input_dim = args.P * args.bottomModel_output_dim
        hidden_dim = max(input_dim // 2, 1)

        self.fc1 = nn.Linear(input_dim, input_dim)
        self.bn1 = nn.BatchNorm1d(input_dim)
        self.fc2 = nn.Linear(input_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.out = nn.Linear(hidden_dim, args.num_class)

        self.apply(weights_init)
        self.device = args.device
        self.to(self.device)

    @staticmethod
    def _activation_stats(tensor: torch.Tensor):
        return {
            "mean": tensor.mean(dim=0),
            "var": tensor.var(dim=0, unbiased=False),
        }

    def _forward_features(self, x: torch.Tensor, collect_bn_stats: bool = False):
        x = x.to(self.device).flatten(1)
        bn_stats = {}

        z1 = self.fc1(x)
        if collect_bn_stats:
            bn_stats["bn1"] = self._activation_stats(z1)
        x = F.relu(self.bn1(z1))

        z2 = self.fc2(x)
        if collect_bn_stats:
            bn_stats["bn2"] = self._activation_stats(z2)
        x = F.relu(self.bn2(z2))
        x = F.dropout(x, p=0.1, training=self.training)
        return x, bn_stats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features, _ = self._forward_features(x, collect_bn_stats=False)
        return self.out(features)

    def forward_with_bn_stats(self, x: torch.Tensor):
        features, bn_stats = self._forward_features(x, collect_bn_stats=True)
        return self.out(features), bn_stats

    def get_bn_reference_stats(self):
        return {
            "bn1": {
                "mean": self.bn1.running_mean.detach().clone(),
                "var": self.bn1.running_var.detach().clone(),
            },
            "bn2": {
                "mean": self.bn2.running_mean.detach().clone(),
                "var": self.bn2.running_var.detach().clone(),
            },
        }

    def bn_stats_regularizer(self, batch_stats, reference_stats=None):
        reference_stats = reference_stats or self.get_bn_reference_stats()
        loss = torch.zeros([], device=self.device)
        for name, stats in batch_stats.items():
            ref = reference_stats[name]
            loss = loss + F.mse_loss(stats["mean"], ref["mean"].to(stats["mean"].device))
            loss = loss + F.mse_loss(stats["var"], ref["var"].to(stats["var"].device))
        return loss

class Model(nn.Module):
    def __init__(self, args, feature_slices=None):
        super(Model, self).__init__()
        self.multies = args.P
        self.D = args.D
        if args.D in ["CIFAR10","CINIC10","Imagenette"]:
            _validate_image_partition_geometry(args)
            chosen_arch = _resolve_image_bottom_arch(args)
            print(f"[Model] image_bottom_arch={chosen_arch} for dataset={args.D}, parties={args.P}")
            self.bottommodels = nn.ModuleList([_build_image_bottom_model(args) for i in range(self.multies)])
        elif args.D == "BM":
            assert feature_slices is not None, "BM  feature_slices"   
            self.feature_slices = feature_slices
                                                   
                             
                                      
                                                     
            self.cuts = [0]
            for s in feature_slices:
                self.cuts.append(self.cuts[-1] + s)


            self.bottommodels = nn.ModuleList([
                BottomModelBM(in_dim=feature_slices[i],
                              embed_dim=args.bottomModel_output_dim,
                              args=args)
                for i in range(self.multies)
            ])
        elif args.D == "NUSWIDE":                             
            assert feature_slices is not None, "NUSWIDE  feature_slices"   
            self.feature_slices = feature_slices
            self.cuts = [0]
            for s in feature_slices:
                self.cuts.append(self.cuts[-1] + s)

            self.bottommodels = nn.ModuleList([
                BottomFCN_NUS(in_dim=feature_slices[i],
                            out_dim=args.bottomModel_output_dim,
                            p_dropout=0.1)
                for i in range(self.multies)
            ])

        else:
            raise ValueError("Unsupported dataset")
                                                                                                
                                                                                             
                                                                                             
                                                                                           
        self.top = _build_top_model(args)
        print(f"[Model] top_model_arch={_resolve_top_model_arch(args)}")
        self.device = args.device
        self.active_party = getattr(args, "active_party", None)
        self.party_dropout_p = float(getattr(args, "party_dropout_p", 0.0))
        self.party_dropout_mode = getattr(args, "party_dropout_mode", "independent")
        self.to(self.device)
        self.DM = args.DM
        if args.DM == "VFLMonitor":
            self.center_loss_weight = args.center_loss_weight
                                              
        if args.DM == "VFLMonitor":
                                         
            self.bottom_out_dim = args.bottomModel_output_dim
            self.center_loss = CenterLoss(num_classes=args.num_class,
                                          feat_dim=self.bottom_out_dim,
                                          device=args.device)
                                                                
        self._cached_embed = None

    def forward(self, x):
        x = x.to(self.device)

                                                                   
        if self.D in ["CIFAR10", "CINIC10", "Imagenette"]:
            H = x.size(2)
            piece = H // self.multies                               
            x_list = list(torch.split(x, piece, dim=2))                     
            if len(x_list) > self.multies:                          
                x_list[-2] = torch.cat((x_list[-2], x_list[-1]), dim=2)          
                x_list = x_list[:-1]                                        

                                                   
                              
                           
                                       
                                   
                                                                                   
                                       
                                                                          
        
        elif self.D == "BM":
                                  
            x_list = [
                x[:, self.cuts[i]: self.cuts[i+1]]                   
                for i in range(self.multies)
            ]
        elif self.D in ["BM", "NUSWIDE"]:
            x_list = [ x[:, self.cuts[i]: self.cuts[i+1]] for i in range(self.multies) ]

        else:
            raise RuntimeError(f"Unsupported dataset {self.D}")

                                              
        embedding_list   = [ self.bottommodels[i](x_list[i]) for i in range(self.multies) ]
        Embedding_Vector = torch.cat(embedding_list, dim=1)              
        
                                                              
        self._cached_embed = Embedding_Vector
        if self.party_dropout_p > 0.0 and self.training:
            if self.active_party is None:
                raise ValueError("party_dropout_p > 0 requires args.active_party")
            top_input = apply_party_dropout(
                Embedding_Vector,
                self.multies,
                Embedding_Vector.shape[1] // self.multies,
                self.active_party,
                drop_probability=self.party_dropout_p,
                mode=self.party_dropout_mode,
                training=True,
            )
        else:
            top_input = Embedding_Vector
        return self.top(top_input)


    def loss(self, pred, label):
                                       
                                                            
                                    
        
           
                 
                                          
                                               
           
        label = label.to(self.device)
        classification_loss = F.cross_entropy(pred, label)

                                         
        if self.DM != "VFLMonitor":
            return classification_loss

                                                                 
        B, PD = self._cached_embed.shape
        embed_dim = PD // self.multies
        feats = self._cached_embed.view(B, self.multies, embed_dim).mean(dim=1)

        cl = self.center_loss(feats, label)
        return classification_loss + self.center_loss_weight * cl

class CenterLoss(nn.Module):
       
                                     
                                     
                                     
       
    def __init__(self, num_classes: int, feat_dim: int, device=None):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim, device=device))

    def forward(self, feats: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        batch_centers = self.centers[labels]                  
        return 0.5 * (feats - batch_centers).pow(2).sum(dim=1).mean()
