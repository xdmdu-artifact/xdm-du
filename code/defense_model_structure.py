import numpy as np
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models

class OutOfParticipant(Exception):
    pass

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
            
class XDMDU(nn.Module):
    def __init__(self, args, active_party):
        super(XDMDU, self).__init__()
        '''
        
        #4096
        self.input_dim = 64 * 8 * 8  
        input_dim = 64 * 8 * 8 # 4096
        '''            
        self.args = args
        self.num_participants = args.P
        self.bottomModel_output_dim = args.bottomModel_output_dim
        self.input_dim = args.bottomModel_output_dim * self.num_participants
        self.attack_method = args.AM
        self.defense_method = args.DM
        self.active_party_or_not = args.act
        if self.active_party_or_not:
            self.active_party = active_party
        
        if self.num_participants <8:
            self.s_score_threshold = 70               
        elif self.num_participants >=8:
            self.s_score_threshold = 39               
        
        self.count = 0
        self.shap_threshold = args.num_class-1      
        self.dump_vflip_debug_records = bool(getattr(args, "dump_vflip_debug_records", False))
                                   

                                      
        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, int(self.input_dim/10*9)),
            nn.BatchNorm1d(int(self.input_dim/10*9)),
            nn.ReLU(True),
            
            nn.Linear(int(self.input_dim/10*9), int(self.input_dim/9*8)),
            nn.BatchNorm1d(int(self.input_dim/9*8)),
            nn.ReLU(True),
            
            nn.Linear(int(self.input_dim/9*8), int(self.input_dim/8*7)), 
            nn.BatchNorm1d(int(self.input_dim/8*7)),
            nn.ReLU(True),
            
            nn.Linear(int(self.input_dim/8*7), int(self.input_dim/7*6)),
            nn.BatchNorm1d(int(self.input_dim/7*6)),
            nn.ReLU(True),
            
            nn.Linear(int(self.input_dim/7*6), int(self.input_dim/6*5)), 
            nn.BatchNorm1d(int(self.input_dim/6*5)),
            nn.ReLU(True),
        )
        
                                       
        self.decoder = nn.Sequential(
            nn.Linear(int(self.input_dim/6*5), int(self.input_dim/7*6)),                
            nn.BatchNorm1d(int(self.input_dim/7*6)),
            nn.ReLU(True),
            
            nn.Linear(int(self.input_dim/7*6), int(self.input_dim/8*7)),                
            nn.BatchNorm1d(int(self.input_dim/8*7)),
            nn.ReLU(True),
            
            nn.Linear(int(self.input_dim/8*7), int(self.input_dim/9*8)),                
            nn.BatchNorm1d(int(self.input_dim/9*8)),
            nn.ReLU(True),
            
            nn.Linear(int(self.input_dim/9*8), int(self.input_dim/10*9)),                
            nn.BatchNorm1d(int(self.input_dim/10*9)),
            nn.ReLU(True),
            
            nn.Linear(int(self.input_dim/10*9), self.input_dim),                            
            nn.BatchNorm1d(int(self.input_dim))
        )
        
        self.dropout = nn.Dropout(0.1)
        self.train_mode = True
        
                          
        self.normalize = False
        self.unit = False
        
                                  
        self.mu = 0
        self.std = 1
        
        self.adaptive_thresholds = {}
        
               
        self.apply(weights_init)
        
              
        self.device = args.device
        self.to(self.device)
        
    def forward(self, x, flagged_passive_dict=None):
        input_tensor = x.to(self.device)
        
        if self.train_mode:
                           
            if self.normalize:
                input_tensor = (input_tensor - self.mu) / self.std
                orig_input_tensor = input_tensor.clone()
                input_tensor = input_tensor.view(input_tensor.shape[0],-1)
            
            '''
            The output has two channels: N-1 targets and one clean class.
            Repair steps:
            1. Create a party mask.
            2. Apply the mask to the input.
            3. Reconstruct the masked input with the MAE.
            '''            
            """
            
            
            Args:
                x (torch.Tensor): input tensor.
            
            Returns:
                dict: N-1 target reconstructions and one clean reconstruction.
            """                           
            
                    
            masked_input_n_minus_one, mask_n_minus_one, target_mask_n_minus_one = self.create_mask(x, mode='n_minus_one')
            latent_n_minus_one = self.encoder(masked_input_n_minus_one.view(x.size(0), -1))
            output_n_minus_one = self.decoder(latent_n_minus_one)
            
                                                       
            if target_mask_n_minus_one is not None:
                                                                                             
                non_zero_indices = (target_mask_n_minus_one.view(-1) == 1).nonzero(as_tuple=True)[0]
                if len(non_zero_indices) > 0:
                    output_n_minus_one_masked = output_n_minus_one.clone()
                    output_n_minus_one_masked.view(-1)[non_zero_indices] = 0
                else:
                    output_n_minus_one_masked = output_n_minus_one
            else:
                output_n_minus_one_masked = output_n_minus_one
            
                    
            masked_input_one_to_one, mask_one_to_one, target_mask_one_to_one = self.create_mask(x, mode='one_to_one')
            latent_one_to_one = self.encoder(masked_input_one_to_one.view(x.size(0), -1))
            output_one_to_one = self.decoder(latent_one_to_one)
            
                                                          
            if target_mask_one_to_one is not None:
                non_zero_indices = (target_mask_one_to_one.view(-1) == 1).nonzero(as_tuple=True)[0]
                if len(non_zero_indices) > 0:
                    output_one_to_one_masked = output_one_to_one.clone()
                    output_one_to_one_masked.view(-1)[non_zero_indices] = 0
                else:
                    output_one_to_one_masked = output_one_to_one
            else:
                output_one_to_one_masked = output_one_to_one
            
                        
            '''
            Apply dropout to the selected representation.
            '''          
            input_tensor = self.dropout(input_tensor)
            latent = self.encoder(input_tensor)
            output = self.decoder(latent)
            
            if self.normalize:
                output = (output * self.std) + self.mu
            
            return {
                'output_n_minus_one': output_n_minus_one,
                'mask_n_minus_one': mask_n_minus_one,
                'target_mask_n_minus_one': target_mask_n_minus_one,
                'output_one_to_one': output_one_to_one,
                'mask_one_to_one': mask_one_to_one,
                'target_mask_one_to_one': target_mask_one_to_one,
                'original_input': x,
                'output': output,
            }
        
        else:
            self.count+=1
                             
            if self.count == 1:
                                    
                pass
            if flagged_passive_dict is None:
                return input_tensor

            sample_parties = []
            flagged_indices = []
            for i in range(input_tensor.shape[0]):
                flagged = flagged_passive_dict.get(i, []) if isinstance(flagged_passive_dict, dict) else flagged_passive_dict[i]
                parties = []
                for p in flagged:
                    p = int(p)
                    if self.active_party_or_not and p == self.active_party:
                        continue
                    if p < 0 or p >= self.num_participants:
                        continue
                    parties.append(p)
                sample_parties.append(parties)
                if parties:
                    flagged_indices.append(i)

            if not flagged_indices:
                return input_tensor

            final_output = input_tensor.clone()
            flagged_tensor = torch.as_tensor(flagged_indices, device=input_tensor.device, dtype=torch.long)
            repair_input = input_tensor.index_select(0, flagged_tensor)
            model_input = (repair_input - self.mu) / self.std if self.normalize else repair_input
            model_input = model_input.view(model_input.shape[0], -1)
            repair_mask = torch.ones_like(model_input)

            for local_i, original_i in enumerate(flagged_indices):
                for p in sample_parties[original_i]:
                    start_idx = p * self.bottomModel_output_dim
                    end_idx = (p + 1) * self.bottomModel_output_dim
                    repair_mask[local_i, start_idx:end_idx] = 0

            was_training = self.training
            if was_training:
                self.eval()
            try:
                latent = self.encoder(model_input * repair_mask)
                reconstructed = self.decoder(latent)
            finally:
                if was_training:
                    self.train()
            if self.normalize:
                reconstructed = (reconstructed * self.std) + self.mu

            for local_i, original_i in enumerate(flagged_indices):
                for p in sample_parties[original_i]:
                    start_idx = p * self.bottomModel_output_dim
                    end_idx = (p + 1) * self.bottomModel_output_dim
                    final_output[original_i, start_idx:end_idx] = reconstructed[local_i, start_idx:end_idx]
            return final_output
            if self.normalize:
                input_tensor = (input_tensor - self.mu) / self.std     
                orig_input_tensor = input_tensor.clone() 
                input_tensor = input_tensor.view(input_tensor.shape[0],-1)
            
            '''
            Legacy Shapley-based repair: 
            1. Count negative Shapley values by class in counter_dict.
            2. Compare each sample label with its Shapley values. 
            3. Build the party mask for each sample.
            '''                                                
                                                         
            XDM_DU_mask = torch.ones_like(input_tensor)

            for i in range(input_tensor.shape[0]):               
                                                   
                              
                for p in flagged_passive_dict[i]:                            
                    if self.active_party_or_not and p == self.active_party:
                        continue
                    start_idx = p * self.bottomModel_output_dim
                    end_idx = (p + 1) * self.bottomModel_output_dim
                    XDM_DU_mask[i, start_idx:end_idx] = 0
            
                                                                            
            latent = self.encoder(input_tensor * XDM_DU_mask)
            reconstructed = self.decoder(latent)
            if self.normalize:
                reconstructed = (reconstructed * self.std) + self.mu

                                                                
            final_output = input_tensor * XDM_DU_mask + reconstructed * (1 - XDM_DU_mask)
            return final_output
    
    def create_mask(self, input_tensor, mode='n_minus_one'):
           
            
        
             
                                             
                                                           
        
                
                                  
           
        
        original_shape = input_tensor.shape
        batch_size = input_tensor.size(0)
                         
        Embedding_vector_dim_size = input_tensor.size(1)
        
        Embedding_vector_dim_per_participant = Embedding_vector_dim_size // self.num_participants

                    
        target_mask = torch.zeros_like(input_tensor)

        if mode == 'n_minus_one':
                       
            mask = torch.ones_like(input_tensor)
            if self.args.act:
                   
                                        
                   
                masked_participant = 0
            else:
                masked_participant = torch.randint(0, self.num_participants, (1,)).item()
            for b in range(batch_size):
                start_idx = masked_participant * Embedding_vector_dim_per_participant
                end_idx = (masked_participant + 1) * Embedding_vector_dim_per_participant
                                                                    
                mask[b, start_idx:end_idx] = 0  
                target_mask[b, start_idx:end_idx] = 1
                                                       

        elif mode == 'one_to_one':
                          
            mask = torch.zeros_like(input_tensor)
            if self.args.act:
                   
                                        
                   
                participant_pairs = torch.tensor([1,0])
            else:
                participant_pairs = torch.randperm(self.num_participants)[:2]
            for b in range(batch_size):
                          
                start_idx_1 = participant_pairs[0] * Embedding_vector_dim_per_participant
                end_idx_1 = (participant_pairs[0] + 1) * Embedding_vector_dim_per_participant
                mask[b, start_idx_1:end_idx_1] = 1

                                                                           

                               
                start_idx_2 = participant_pairs[1] * Embedding_vector_dim_per_participant
                end_idx_2 = (participant_pairs[1] + 1) * Embedding_vector_dim_per_participant
                target_mask[b, start_idx_2:end_idx_2] = 1

                                                                           
                                                      

        else:
            raise ValueError("Unsupported mode. Use 'n_minus_one' or 'one_to_one'.")

                  
        mask = mask.view(original_shape)
        target_mask = target_mask.view(original_shape)

        return input_tensor * mask, mask, target_mask
    
    def set_mode(self, train=True):
                    
        self.train_mode = train
    
    def set_Normalization(self,mu,std):
        self.mu = mu
        self.std = std
                                                         
    
    def set_adaptive_threshold(self, Htrain):
        print(f" adaptive threshold          ")
        scores = {i: [] for i in range(self.num_participants)}

        with torch.no_grad():
            for each_emb in Htrain:                                                   
                                                          
                for i in range(self.num_participants):
                                             
                    mask = torch.zeros_like(each_emb)
                                                
                                                            
                    for j in range(self.num_participants):
                        if j != i:
                            mask[j*self.bottomModel_output_dim : (j+1)*self.bottomModel_output_dim] = 1

                                         
                    x_in = (each_emb * mask).unsqueeze(0)                
                    if self.normalize:
                        x_in = (x_in - self.mu) / self.std
                    recon = self.decoder(self.encoder(x_in))               

                                                                
                    hi_true  = each_emb[i*self.bottomModel_output_dim : (i+1)*self.bottomModel_output_dim]
                    hi_recon = recon[0, i*self.bottomModel_output_dim : (i+1)*self.bottomModel_output_dim]
                    s_i = (hi_recon - hi_true).norm(2).item()

                          
                    scores[i].append(s_i)

                             
        rho = 2.0      
        for i in range(self.num_participants):
            s_tensor = torch.tensor(scores[i])
            mu_i = s_tensor.mean().item()
            sigma_i = s_tensor.std().item()
            self.adaptive_thresholds[i] = mu_i + rho * sigma_i
    
    def loss(self, MAE_output):
        MAE_loss_class = VerticalFLMAELoss()
        MAE_loss = MAE_loss_class(MAE_output)
        return MAE_loss


class CorrectedXDMDU(XDMDU):
                                                                            

                                                                           
                                                                            
                                                                             
                                                                
       

    def __init__(self, args, active_party):
        super().__init__(args, active_party)
        self.active_party = int(active_party)
        self.active_party_or_not = True
        if not 0 <= self.active_party < self.num_participants:
            raise ValueError(
                f"active_party={self.active_party} is outside P={self.num_participants}"
            )
        self.passive_parties = [
            party for party in range(self.num_participants)
            if party != self.active_party
        ]
        if not self.passive_parties:
            raise ValueError("CorrectedXDMDU requires at least one passive party")

    def create_mask(self, input_tensor, mode='n_minus_one'):
        if mode not in {'n_minus_one', 'one_to_one'}:
            raise ValueError("Unsupported mode. Use 'n_minus_one' or 'one_to_one'.")
        if input_tensor.ndim != 2:
            raise ValueError(
                "CorrectedXDMDU expects concatenated embeddings with shape [B, P*D]"
            )
        if input_tensor.size(1) != self.input_dim:
            raise ValueError(
                f"Expected embedding dimension {self.input_dim}, got {input_tensor.size(1)}"
            )

        batch_size = input_tensor.size(0)
        device = input_tensor.device
        target_choices = torch.as_tensor(self.passive_parties, device=device)
        chosen = target_choices[
            torch.randint(len(self.passive_parties), (batch_size,), device=device)
        ]
        mask = torch.zeros_like(input_tensor) if mode == 'one_to_one' else torch.ones_like(input_tensor)
        target_mask = torch.zeros_like(input_tensor)
        d = int(self.bottomModel_output_dim)

        for row, party_tensor in enumerate(chosen):
            party = int(party_tensor.item())
            start, end = party * d, (party + 1) * d
            mask[row, start:end] = 0
            target_mask[row, start:end] = 1
            if mode == 'one_to_one':
                active_start = self.active_party * d
                mask[row, active_start:active_start + d] = 1

        return input_tensor * mask, mask, target_mask

    def forward(self, x, flagged_passive_dict=None):
        if self.train_mode:
            return super().forward(x, flagged_passive_dict=flagged_passive_dict)

        input_tensor = x.to(self.device)
        if flagged_passive_dict is None:
            return input_tensor
        flagged_by_row = {}
        for row in range(input_tensor.size(0)):
            if isinstance(flagged_passive_dict, dict):
                flagged = flagged_passive_dict.get(row, [])
            else:
                flagged = flagged_passive_dict[row]
            for party in flagged:
                party = int(party)
                if 0 <= party < self.num_participants and party != self.active_party:
                    flagged_by_row.setdefault(row, set()).add(party)
        if not flagged_by_row:
            return input_tensor

        rows = sorted(flagged_by_row)
        row_indices = torch.as_tensor(rows, device=input_tensor.device, dtype=torch.long)
        repair_input = input_tensor.index_select(0, row_indices)
        model_input = (repair_input - self.mu) / self.std if self.normalize else repair_input
        model_input = model_input.view(model_input.size(0), -1)
        mask = torch.ones_like(model_input)
        dimension = int(self.bottomModel_output_dim)
        for local_idx, row in enumerate(rows):
            for party in flagged_by_row[row]:
                start = party * dimension
                mask[local_idx, start:start + dimension] = 0

        was_training = self.training
        if was_training:
            self.eval()
        try:
            reconstructed = self.decoder(self.encoder(model_input * mask))
        finally:
            if was_training:
                self.train()
        if self.normalize:
            reconstructed = reconstructed * self.std + self.mu

        repaired = input_tensor.clone()
        for local_idx, row in enumerate(rows):
            for party in flagged_by_row[row]:
                start = party * dimension
                end = start + dimension
                repaired[row, start:end] = reconstructed[local_idx, start:end]
        return repaired

class VerticalFLMAELoss(nn.Module):
    def __init__(self, alpha=1, beta=0.1, gamma=0.1):
           
                             
        
             
                                    
                                   
           
        super(VerticalFLMAELoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
    
    def forward(self, model_output):
           
               
        
             
                                          
        
                
                                
           
        output_n_minus_one = model_output['output_n_minus_one']
        mask_n_minus_one = model_output['mask_n_minus_one']
        target_mask_n_minus_one = model_output['target_mask_n_minus_one']
        output_one_to_one = model_output['output_one_to_one']
        mask_one_to_one = model_output['mask_one_to_one']
        target_mask_one_to_one = model_output['target_mask_one_to_one']
        original_input = model_output['original_input']
                                              
        
                        
                                                          
                                           
                                                              
                     
                                                                        
        
                                                          
                                           
                                                              
        
                        
                                                                
                                                                              
                                                              
                                                                            
        
                           
                                                                                                
                                                                                    
        
                          
                                                                  
                                                                

                                                             
                                                                       
                                                                                    
        
        B = mask_n_minus_one.size()[0]
        mask_n_minus_one = mask_n_minus_one.view(B,-1)
        target_mask_n_minus_one = target_mask_n_minus_one.view(B,-1)
        
        mask_one_to_one = mask_one_to_one.view(B,-1)
        target_mask_one_to_one = target_mask_one_to_one.view(B,-1)
        
        original_input = original_input.view(B,-1)
        
        
        
                     
                                       
                                                         
                                                          
           
        loss_n_minus_one = F.mse_loss(
            output_n_minus_one[mask_n_minus_one == 0], 
            original_input[target_mask_n_minus_one == 1]
        )
        
                     
                                      
                                                              
                                                         
           
        loss_one_to_one = F.mse_loss(
            output_one_to_one[target_mask_one_to_one == 1], 
            original_input[target_mask_one_to_one == 1]
        )
        
             
                 
             
                                  
                                                                  
                                                                 
        
                
                                                     
                                                   
                                                 
                                       
                                                
                                      
        
                                                     
                                                   
        '''
        total_loss = self.alpha * loss_n_minus_one + self.beta * loss_one_to_one + self.gamma * identity_loss
        '''       
        total_loss = self.alpha * loss_n_minus_one + self.beta * loss_one_to_one
        
        return total_loss
    
                                                     
class PredictModel(nn.Module):
    def __init__(self, args, active_party, passive_party):
        super(PredictModel, self).__init__()
        self.multies = args.P
        
                            
                                                                                                 
        
        self.input_dim = args.bottomModel_output_dim
        self.active_party = active_party
        self.passive_party = passive_party                       
        
                                                 
                                          
                                        
                                                                           
        '''
        x
        '''
                                                                                        
                                                             
                                                                                                 
                                                            
                                                                                                
                                                            
                                                                                                  
                                                            
                                                                                                    
                                                            
        
                                                                                                    
                                                            
                                                                                                  
                                                            
                                                                                                
                                                            
                                                                                                 
                                                             
                                                                           
                                                         
        
        '''
        x
        '''
        self.fc1 = nn.Linear(self.input_dim, int(self.input_dim*1.5))  
        self.bn1 = nn.BatchNorm1d(int(self.input_dim*1.5))
        self.fc2 = nn.Linear(int(self.input_dim*1.5), int(self.input_dim*2))  
        self.bn2 = nn.BatchNorm1d(int(self.input_dim*2))
        self.fc3 = nn.Linear(int(self.input_dim*2), int(self.input_dim*3))  
        self.bn3 = nn.BatchNorm1d(int(self.input_dim*3))
        self.fc4 = nn.Linear(int(self.input_dim*3), int(self.input_dim*4))    
        self.bn4 = nn.BatchNorm1d(int(self.input_dim*4))
        self.fc5 = nn.Linear(int(self.input_dim*4), int(self.input_dim*5))      
        self.bn5 = nn.BatchNorm1d(int(self.input_dim*5))
        
        self.fc6 = nn.Linear(int(self.input_dim*5), int(self.input_dim*4))     
        self.bn6 = nn.BatchNorm1d(int(self.input_dim*4))
        self.fc7 = nn.Linear(int(self.input_dim*4), int(self.input_dim*3))  
        self.bn7 = nn.BatchNorm1d(int(self.input_dim*3))
        self.fc8 = nn.Linear(int(self.input_dim*3), int(self.input_dim*2)) 
        self.bn8 = nn.BatchNorm1d(int(self.input_dim*2))
        self.fc9 = nn.Linear(int(self.input_dim*2), int(self.input_dim*1.5))  
        self.bn9 = nn.BatchNorm1d(int(self.input_dim*1.5))
        self.fc10 = nn.Linear(int(self.input_dim*1.5), self.input_dim)  
        self.bn10 = nn.BatchNorm1d(int(self.input_dim))
        
        self.dropout = nn.Dropout(0.1)

        self.apply(weights_init)
        self.device = args.device
        self.to(self.device)

    def forward(self, x):
        x = x.to(self.device)

        x = x.view(x.size(0), -1)
                                                       
                      
        x = F.leaky_relu(self.bn1(self.fc1(x)))
        x = F.leaky_relu(self.bn2(self.fc2(x)))
        x = F.leaky_relu(self.bn3(self.fc3(x)))
        x = F.leaky_relu(self.bn4(self.fc4(x)))
                                 
        x = F.leaky_relu(self.bn5(self.fc5(x)))
                                 
        x = F.leaky_relu(self.bn6(self.fc6(x)))
                                 
        x = F.leaky_relu(self.bn7(self.fc7(x)))
        x = F.leaky_relu(self.bn8(self.fc8(x)))
        x = F.leaky_relu(self.bn9(self.fc9(x)))
        x = F.leaky_relu(self.bn10(self.fc10(x)))
                                 
                                 
                                 
                                           
                             
                                           
                               
                                           
                               
                                           
                               
                                           
                                           
                          
        return x.view(x.size(0),self.input_dim)
    
    def loss(self, active_predict, passive_original):
        mse_loss = F.mse_loss(
            active_predict, passive_original
        )
        return mse_loss

class MAE(nn.Module):
    def __init__(self, args, active_party):
        super(MAE, self).__init__()
        '''
        
        #4096
        self.input_dim = 64 * 8 * 8  
        input_dim = 64 * 8 * 8 # 4096
        '''            
        self.args = args
        self.num_participants = args.P
        self.bottomModel_output_dim = args.bottomModel_output_dim
        self.input_dim = args.bottomModel_output_dim * self.num_participants
        self.attack_method = args.AM
        self.defense_method = args.DM
        self.active_party_or_not = args.act
        if self.active_party_or_not:
            self.active_party = active_party
                                            
        
                                      
                                                        
                                         
                                                        
        self.cantWork = 1 
        if args.AM =="VILLIAN":
            if args.P == 8:
                self.s_score_threshold = 8
            elif args.P == 4:
                self.s_score_threshold = 7
            else:
                self.s_score_threshold = self.cantWork
        elif args.AM == "TIFS":
            if args.P == 8:
                self.s_score_threshold = 10
            elif args.P == 4:
                self.s_score_threshold = 20
            else:
                self.s_score_threshold = self.cantWork
                                      
                                                        
                                         
                                                        
            
         
        
        self.count = 0
        self.shap_threshold = args.num_class-1      
        self.dump_vflip_debug_records = bool(getattr(args, "dump_vflip_debug_records", False))
                                   

                                      
        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, int(self.input_dim/10*9)),
            nn.BatchNorm1d(int(self.input_dim/10*9)),
            nn.ReLU(True),
            
            nn.Linear(int(self.input_dim/10*9), int(self.input_dim/9*8)),
            nn.BatchNorm1d(int(self.input_dim/9*8)),
            nn.ReLU(True),
            
            nn.Linear(int(self.input_dim/9*8), int(self.input_dim/8*7)), 
            nn.BatchNorm1d(int(self.input_dim/8*7)),
            nn.ReLU(True),
            
            nn.Linear(int(self.input_dim/8*7), int(self.input_dim/7*6)),
            nn.BatchNorm1d(int(self.input_dim/7*6)),
            nn.ReLU(True),
            
            nn.Linear(int(self.input_dim/7*6), int(self.input_dim/6*5)), 
            nn.BatchNorm1d(int(self.input_dim/6*5)),
            nn.ReLU(True),
            
                                                                                   
                                                        
                            
            
                                                                                              
                                                        
                            
            
                                                                                              
                                                        
                            

                                                                                  
                                                 
                            

                                                                                
                                                 
                            
        )
        
                                       
        self.decoder = nn.Sequential(
                                                                                
                                                 
                            

                                                                                  
                                                   
                            

                                                                                              
                                                        
                            
            
                                                                                              
                                                        
                            
            
                                                                                               
                                                 
            
            nn.Linear(int(self.input_dim/6*5), int(self.input_dim/7*6)),                
            nn.BatchNorm1d(int(self.input_dim/7*6)),
            nn.ReLU(True),
            
            nn.Linear(int(self.input_dim/7*6), int(self.input_dim/8*7)),                
            nn.BatchNorm1d(int(self.input_dim/8*7)),
            nn.ReLU(True),
            
            nn.Linear(int(self.input_dim/8*7), int(self.input_dim/9*8)),                
            nn.BatchNorm1d(int(self.input_dim/9*8)),
            nn.ReLU(True),
            
            nn.Linear(int(self.input_dim/9*8), int(self.input_dim/10*9)),                
            nn.BatchNorm1d(int(self.input_dim/10*9)),
            nn.ReLU(True),
            
            nn.Linear(int(self.input_dim/10*9), self.input_dim),                            
            nn.BatchNorm1d(int(self.input_dim))
        )
        
        self.dropout = nn.Dropout(0.1)
        self.train_mode = True
                
                                                            
                                                            
                                                            
                                                            
                                                            
                                                            
                                                            
                                                            
                                                            
                                                            
        
                          
        self.normalize = False
        self.unit = False
                          
        
                                  
        self.mu = 0
        self.std = 1
        
        self.adaptive_thresholds = {}
        
               
        self.apply(weights_init)
        
              
        self.device = args.device
        self.to(self.device)
        
    def forward(self, x, counter_dict=None):
        input_tensor = x.to(self.device)
                                                             
        
        if self.train_mode:
                           
            if self.normalize:
                input_tensor = (input_tensor - self.mu) / self.std
                orig_input_tensor = input_tensor.clone()
                input_tensor = input_tensor.view(input_tensor.shape[0],-1)
            
            '''
            The output has two channels: N-1 targets and one clean class.
            Repair steps:
            1. Create a party mask.
            2. Apply the mask to the input.
            3. Reconstruct the masked input with the MAE.
            '''            
            """
            
            
            Args:
                x (torch.Tensor): input tensor.
            
            Returns:
                dict: N-1 target reconstructions and one clean reconstruction.
            """                           
            
                    
            masked_input_n_minus_one, mask_n_minus_one, target_mask_n_minus_one = self.create_mask(x, mode='n_minus_one')
            latent_n_minus_one = self.encoder(masked_input_n_minus_one.view(x.size(0), -1))
            output_n_minus_one = self.decoder(latent_n_minus_one)
            
                                                       
            if target_mask_n_minus_one is not None:
                                                                                             
                non_zero_indices = (target_mask_n_minus_one.view(-1) == 1).nonzero(as_tuple=True)[0]
                if len(non_zero_indices) > 0:
                    output_n_minus_one_masked = output_n_minus_one.clone()
                    output_n_minus_one_masked.view(-1)[non_zero_indices] = 0
                else:
                    output_n_minus_one_masked = output_n_minus_one
            else:
                output_n_minus_one_masked = output_n_minus_one
            
                    
            masked_input_one_to_one, mask_one_to_one, target_mask_one_to_one = self.create_mask(x, mode='one_to_one')
            latent_one_to_one = self.encoder(masked_input_one_to_one.view(x.size(0), -1))
            output_one_to_one = self.decoder(latent_one_to_one)
            
                                                          
            if target_mask_one_to_one is not None:
                non_zero_indices = (target_mask_one_to_one.view(-1) == 1).nonzero(as_tuple=True)[0]
                if len(non_zero_indices) > 0:
                    output_one_to_one_masked = output_one_to_one.clone()
                    output_one_to_one_masked.view(-1)[non_zero_indices] = 0
                else:
                    output_one_to_one_masked = output_one_to_one
            else:
                output_one_to_one_masked = output_one_to_one
            
                        
            '''
            Apply dropout to the selected representation.
            '''          
            input_tensor = self.dropout(input_tensor)
            latent = self.encoder(input_tensor)
            output = self.decoder(latent)
            
            if self.normalize:
                output = (output * self.std) + self.mu
            
            return {
                'output_n_minus_one': output_n_minus_one,
                'mask_n_minus_one': mask_n_minus_one,
                'target_mask_n_minus_one': target_mask_n_minus_one,
                'output_one_to_one': output_one_to_one,
                'mask_one_to_one': mask_one_to_one,
                'target_mask_one_to_one': target_mask_one_to_one,
                'original_input': x,
                'output': output,
            }
        
        else:
            self.count+=1
                             
            if self.count == 1:
                print("Eval mode")
                
                '''
                test
                '''
                print("MAE evaluation: first batch")
                print("adaptive_thresholds =", list(self.adaptive_thresholds.items()))
                
                if self.count == 1:
                    print("Eval mode")
                    print("threshold keys:", list(self.adaptive_thresholds.keys())[:5], "...")
                    print("threshold samples t_0, t_1, t_2 =", 
                        self.adaptive_thresholds.get(0, None),
                        self.adaptive_thresholds.get(1, None),
                        self.adaptive_thresholds.get(2, None))
                    
            if self.normalize:
                input_tensor = (input_tensor - self.mu) / self.std     
                orig_input_tensor = input_tensor.clone() 
                input_tensor = input_tensor.view(input_tensor.shape[0],-1)
                
            if self.defense_method == "VFLIP":
                orig_input_tensor = input_tensor.clone() 
                                                                
                s_score = torch.zeros([input_tensor.shape[0], self.num_participants, self.num_participants]).to(self.device)                                      
                                                       
                for i in range(self.num_participants):
                    mask = torch.zeros_like(orig_input_tensor).to(self.device)                
                    mask[:, i*self.bottomModel_output_dim:(i+1)*self.bottomModel_output_dim] = 1

                    mask_input = (mask * orig_input_tensor).view(input_tensor.shape)
                    latent = self.encoder(mask_input)
                    
                    recon = self.decoder(latent)
                    
                    for j in range(self.num_participants):
                        if i == j:
                            continue
                                          
                        norm_for_j = torch.norm(
                            recon[ :, j*self.bottomModel_output_dim:(j+1)*self.bottomModel_output_dim] - 
                            input_tensor[ :, j*self.bottomModel_output_dim:(j+1)*self.bottomModel_output_dim],
                            dim=1
                        ) 
                        
                        for k in range(norm_for_j.shape[0]): 
                            s_score[k,i,j] = norm_for_j[k]
                
                if self.count == 1:                                   
                                                     
                    sample0_scores = s_score[0]                        
                    print("VFLIP score matrix for the first sample:\n", sample0_scores.cpu().numpy())

                '''
                # Apply voting to build the repair mask.
                # Create mask based on voting
                voting_matrix = torch.sum((s_score > self.s_score_threshold).int(), dim=1) #  sample  sample 
                '''                           
                
                                                                    
                if hasattr(self, "adaptive_thresholds") and \
                len(self.adaptive_thresholds) == self.num_participants:
                    thr_vec = torch.tensor([self.adaptive_thresholds[p]
                                            for p in range(self.num_participants)],
                                        device=self.device).view(1, 1, -1)                   
                    exceed = (s_score > thr_vec)                           
                else:                                                 
                    exceed = (s_score > self.s_score_threshold)

                                           
                voting_matrix = exceed.int().sum(dim=1)                  

                MAE_mask = torch.ones_like(input_tensor)
                                               
                
                '''
                # Initialize the repair mask.
                '''      
                           
                if getattr(self, "dump_vflip_debug_records", False):
                    score_dump = s_score.reshape(s_score.shape[0], -1).detach().cpu().numpy()
                    voting_dump = voting_matrix.detach().cpu().numpy()
                    if self.count < 21:
                        with open("clean_sscore_record.txt", "a") as f:
                            np.savetxt(f, score_dump)
                        with open("clean_voting_record.txt", "a") as f:
                            np.savetxt(f, voting_dump)
                    else:
                        with open("poisoned_sscore_record.txt", "a") as f:
                            np.savetxt(f, score_dump)
                        with open("poisoned_voting_record.txt", "a") as f:
                            np.savetxt(f, voting_dump)
                
                
                                            
                testtesttest = 0
                for i in range(voting_matrix.shape[0]):                     
                    for j in range(voting_matrix.shape[1]):                                    
                                                          
                                                               
                                                                                         
                                                                                       
                                      
                        if voting_matrix[i,j].item() > int(self.num_participants/2): 
                            testtesttest+=1
                                                              
                                      
                            MAE_mask[i, j*self.bottomModel_output_dim:(j+1)*self.bottomModel_output_dim] = 0                                   
                print(f" batch x       {testtesttest}    ")
                if torch.all(MAE_mask == 1):
                    return input_tensor               
                
                                                                
                latent = self.encoder(input_tensor * MAE_mask)
                reconstructed = self.decoder(latent)
                if self.normalize:
                    reconstructed = (reconstructed * self.std) + self.mu

                                                                    
                final_output = input_tensor * MAE_mask + reconstructed * (1 - MAE_mask)
                return final_output

            
            elif self.defense_method == "SHAP":
                   
                                      
                                                                                    
                                                                      
                                             
                   
                MAE_mask = torch.ones_like(input_tensor)
                for p in range(self.num_participants):
                    if self.active_party_or_not==True and p == self.active_party:
                        continue
                    else:
                        sample_mask = (counter_dict[p] >= self.shap_threshold)
                        for i in range(input_tensor.shape[0]):
                            if sample_mask[i]:
                                MAE_mask[i, p*self.bottomModel_output_dim:(p+1)*self.bottomModel_output_dim] = 0
                
                                                                
                                               
                
                                    
                                                            
                    
                               
            
                               
                
                                                                                
                latent = self.encoder(input_tensor * MAE_mask)
                reconstructed = self.decoder(latent)
                if self.normalize:
                    reconstructed = (reconstructed * self.std) + self.mu

                                                                    
                final_output = input_tensor * MAE_mask + reconstructed * (1 - MAE_mask)
                return final_output
                    
    
    def create_mask(self, input_tensor, mode='n_minus_one'):
           
            
        
             
                                             
                                                           
        
                
                                  
           
        
        original_shape = input_tensor.shape
        batch_size = input_tensor.size(0)
                         
        Embedding_vector_dim_size = input_tensor.size(1)
        
        Embedding_vector_dim_per_participant = Embedding_vector_dim_size // self.num_participants

                    
        target_mask = torch.zeros_like(input_tensor)

        if mode == 'n_minus_one':
                       
            mask = torch.ones_like(input_tensor)
            if self.args.act:
                   
                                        
                   
                masked_participant = 0
            else:
                masked_participant = torch.randint(0, self.num_participants, (1,)).item()
            for b in range(batch_size):
                start_idx = masked_participant * Embedding_vector_dim_per_participant
                end_idx = (masked_participant + 1) * Embedding_vector_dim_per_participant
                                                                    
                mask[b, start_idx:end_idx] = 0  
                target_mask[b, start_idx:end_idx] = 1
                                                       

        elif mode == 'one_to_one':
                          
            mask = torch.zeros_like(input_tensor)
            if self.args.act:
                   
                                        
                   
                participant_pairs = torch.tensor([1,0])
            else:
                participant_pairs = torch.randperm(self.num_participants)[:2]
            for b in range(batch_size):
                          
                start_idx_1 = participant_pairs[0] * Embedding_vector_dim_per_participant
                end_idx_1 = (participant_pairs[0] + 1) * Embedding_vector_dim_per_participant
                mask[b, start_idx_1:end_idx_1] = 1

                                                                           

                               
                start_idx_2 = participant_pairs[1] * Embedding_vector_dim_per_participant
                end_idx_2 = (participant_pairs[1] + 1) * Embedding_vector_dim_per_participant
                target_mask[b, start_idx_2:end_idx_2] = 1

                                                                           
                                                      

        else:
            raise ValueError("Unsupported mode. Use 'n_minus_one' or 'one_to_one'.")

                  
        mask = mask.view(original_shape)
        target_mask = target_mask.view(original_shape)

        return input_tensor * mask, mask, target_mask
        
                                             
                                                 
        
                                           
                                                      
        
                                   
                                                  
                           
                                                                                   
                                         
                                                                                                        
                                                   
                
                                                                                                              
                                                          
        
                                    
                                                   
                            
                                                                           
                                         
                                                                                                            
                                                                                                                  
        
                     
                                          
                                                        
        
                                       
                                                    
        
                                                       
        
    
    def set_mode(self, train=True):
                    
        self.train_mode = train
    
    def set_Normalization(self,mu,std):
        self.mu = mu
        self.std = std
                                                         
    
    def set_adaptive_threshold(self, Htrain):
        print(f" adaptive threshold          ")
        scores = {i: [] for i in range(self.num_participants)}

        with torch.no_grad():
            for each_emb in Htrain:                                                   
                                                          
                for i in range(self.num_participants):
                                             
                    mask = torch.zeros_like(each_emb)
                                                
                                                            
                    for j in range(self.num_participants):
                        if j != i:
                            mask[j*self.bottomModel_output_dim : (j+1)*self.bottomModel_output_dim] = 1

                                         
                    x_in = (each_emb * mask).unsqueeze(0)                
                    if self.normalize:
                        x_in = (x_in - self.mu) / self.std
                    recon = self.decoder(self.encoder(x_in))               

                                                                
                    hi_true  = each_emb[i*self.bottomModel_output_dim : (i+1)*self.bottomModel_output_dim]
                    hi_recon = recon[0, i*self.bottomModel_output_dim : (i+1)*self.bottomModel_output_dim]
                    s_i = (hi_recon - hi_true).norm(2).item()

                          
                    scores[i].append(s_i)

                             
        rho = 2.0      
        for i in range(self.num_participants):
            s_tensor = torch.tensor(scores[i])
            mu_i = s_tensor.mean().item()
            sigma_i = s_tensor.std().item()
            self.adaptive_thresholds[i] = mu_i + rho * sigma_i
    
    def loss(self, MAE_output):
        MAE_loss_class = VerticalFLMAELoss()
        MAE_loss = MAE_loss_class(MAE_output)
        return MAE_loss

