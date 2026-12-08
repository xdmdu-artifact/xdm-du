import numpy as np
import torch
from Attack import _split_for_parties


def generate_target_clean_vecs(model, stealset, args, attacker_list):
    targetloader = torch.utils.data.DataLoader(stealset, batch_size=500, shuffle=True)
    return generate_vec(model, targetloader, args, attacker_list)


def generate_vec(model, dataloader, args, attacker_list):
    attacker_clean_vec_dict = {}
    with torch.inference_mode(mode=True):
        model.eval()
        for attacker in attacker_list:
            vecs = []
            for x_in, y_in, _ in dataloader:
                x_in = x_in.to(args.device)
                x_list = _split_for_parties(x_in, args.P, args.D)
                embedding = model.bottommodels[attacker](x_list[attacker]).detach().cpu().numpy()
                vecs.append(embedding)
            attacker_clean_vec_dict[attacker] = np.concatenate(vecs, axis=0)
    return attacker_clean_vec_dict
