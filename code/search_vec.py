import numpy as np
import torch


def search_vec(attacker_center_dict, attacker_clean_vec_dict, args, attacker_list):
    attacker_target_vec_dict = {}
    for attacker in attacker_list:
        center = torch.tensor(attacker_center_dict[attacker])
        target_clean_vecs = torch.tensor(attacker_clean_vec_dict[attacker])
        max_length = torch.max(torch.norm(target_clean_vecs, dim=1, p=2))
        target_vec = center * max_length / torch.norm(center, p=2) * 0.85
        target_vec = target_vec.detach().cpu().numpy()
        target_vec = np.asarray(target_vec, dtype=np.float32).reshape(-1)
        dim = int(args.bottomModel_output_dim)
        if target_vec.size < dim:
            raise ValueError(
                f"TIFS target vector for attacker {attacker} has {target_vec.size} values, "
                f"but bottomModel_output_dim={dim}."
            )
        target_vec = target_vec[:dim]
        attacker_target_vec_dict[attacker] = target_vec
    return attacker_target_vec_dict
