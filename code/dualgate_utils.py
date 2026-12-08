import torch, torch.nn.functional as F
import torch

                                      
def _median(t, dim=0): return t.median(dim=dim, keepdim=False).values
def _mad(t, dim=0):
    med = _median(t, dim)
    return (t - med.unsqueeze(dim)).abs().median(dim, False).values + 1e-6

                                       
def cos_distance(orig, rec):                         
    return 1 - F.cosine_similarity(orig, rec, dim=2)          

                                      
                  
                                                              
                                                 
                                                                      
                                       
                               
    
                                                       
                                                                            
                                                                            
    
                                    
                                                                              
                                                                               

                                                                            
    
                        
                           
                                   
                                                        
                                                        
        
                                    
@torch.no_grad()
def compute_cos_robust_stats(def_model, concat_emb, labels):
       
                                           
                                   
       
    device = concat_emb.device
    B, P   = labels.size(0), def_model.args.P
    D      = def_model.args.bottomModel_output_dim
    C      = def_model.args.num_class

                                                 
    x_norm   = (concat_emb - def_model.mu) / def_model.std               
    latent   = def_model.encoder(x_norm)
    rec_norm = def_model.decoder(latent)
    rec      = rec_norm * def_model.std + def_model.mu                    
                                

                                                                  
    v_orig = concat_emb.view(B, P, D)                                        
    v_pred = rec       .view(B, P, D)
    cosmat = 1 - F.cosine_similarity(v_orig, v_pred, dim=2)                

                                                                       
    cos_med = torch.zeros(C, P, device=device)
    cos_mad = torch.zeros_like(cos_med)
    for c in range(C):
        idx = (labels == c)
        if idx.any():
            v      = cosmat[idx]                                
            med    = v.median(dim=0).values
            mad    = (v - med).abs().median(dim=0).values
            cos_med[c] = med
            cos_mad[c] = mad.clamp(min=1e-3)                         

                                                                            
    def_model.cos_med.copy_(cos_med)
    def_model.cos_mad.copy_(cos_mad)

    print(f"[INFO] cos_med  range: {cos_med.min():.4f} ~ {cos_med.max():.4f}")
    print(f"[INFO] cos_mad  range: {cos_mad.min():.4f} ~ {cos_mad.max():.4f}")


                                      
                         
                                      
                                                       
                                                              
                                                         
                                      
                                
                                                      
         
                            
                                                       
                          
                                
         
                       
                          
                                      

                                                                              
                                                       
                                                           
                                                         
                                                                                           
           
                               
                                                              
                                                      
                                   
                                                           
                                                                                                        

                                                                               
                                                     
                                                                
                                   
                                                                   
                                                                           

                                                                            
                                                                     
                                                                    
                                                             
                                                                       

                       
                                
                                                          
                                                          
                                        
           
                                 

                                                 
                         
                                      
                                                       
                                                                     
                                                                   
                                      
                                 
                               

         
                            

                                                  
                                                  
                                     
                               
                           
         

                       
                        
                              

                                                    
                                                                          
                                                                          
                                                                                      
                                                              
                                                                          
                                   
                                                                          

                                                              
                               
                                                                         
           
                                            
                                            
                                                                  

                                            
                             
                                                               
                                 
                                                                                 
                                                                       

                                            
                              
                              

                                  
                                                                     
                                                            
                                                              

                                                  
                                                        
                             
                                                       

                         
                              

                                    
                       
                                                         
           
                     

                                    
def make_dualgate_mask(
        shap, cos, cls_idx, act_pid,
        *,                                           
        shap_up=None, shap_down=None,
        shap_med=None, shap_mad=None,
        cos_med=None,  cos_mad=None,
        k_shap=1.0, k_cos=1.0,
        return_counts=True):

       
                          
                                                    
             
                                                     
                                        
                               
       
    B, P = shap.shape
    device  = shap.device
    arangeB = torch.arange(B, device=device)
    cls_idx = cls_idx.to(torch.long)

                                                                            
    if shap_up is not None and shap_down is not None:
        s1_bool = (shap > shap_up) | (shap < shap_down)                         
        active_low = shap[arangeB, act_pid] < shap_down[arangeB, act_pid]
    else:
        med_b = shap_med[cls_idx]                                               
        mad_b = shap_mad[cls_idx]
        s1_bool   = (shap - med_b).abs() > k_shap * mad_b
        active_low = shap[arangeB, act_pid] < (med_b[:, act_pid] - k_shap * mad_b[:, act_pid])

                                                                            
    if cos_med is not None and cos_mad is not None:
        cos_th_b = cos_med[cls_idx] + k_cos * cos_mad[cls_idx]                  
        s2_bool  = cos > cos_th_b
    else:                                                                              
        s2_bool  = torch.zeros_like(shap, dtype=torch.bool, device=device)
    
                                                                    
                                        
    s2_bool |= (cos > 1.0)                              

                                                                       
    and_bool = s1_bool & s2_bool                                                
    has_and  = and_bool.any(dim=1)                                                 

                            
    fallback_mask = torch.where(active_low.unsqueeze(1),                        
                                s1_bool | s2_bool,                                     
                                s2_bool)                                         

                                                     
    mask = torch.where(has_and.unsqueeze(1), and_bool, fallback_mask)           

                       
    mask[:, act_pid] = False

                                                                           
    if return_counts:
        shap_cnt = int(s1_bool.sum().item())
        cos_cnt  = int(s2_bool.sum().item())
        and_cnt  = int(and_bool.sum().item())
        return mask, shap_cnt, cos_cnt, and_cnt
    else:
        return mask, None, None, None