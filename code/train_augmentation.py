                                                                   

from __future__ import annotations

import torch
import torch.nn.functional as F


IMAGE_NORMALIZATION = {
    "CIFAR10": ((0.49139968, 0.48215827, 0.44653124),
                (0.24703233, 0.24348505, 0.26158768)),
    "CINIC10": ((0.47889522, 0.47227842, 0.43047404),
                (0.24205776, 0.23828046, 0.25874835)),
}

SUPPORTED_AUGMENTATION = {
    ("VILLIAN", "CIFAR10"),
    ("TIFS", "CIFAR10"),
    ("VILLIAN", "CINIC10"),
}


def validate_train_augmentation(mode: str, attack: str, dataset: str) -> None:
                                                                                         
    if mode not in {"none", "flip", "flipcrop", "flip_partycrop"}:
        raise ValueError(f"unsupported train augmentation: {mode!r}")
    if mode == "none":
        return
    if (attack, dataset) not in SUPPORTED_AUGMENTATION:
        allowed = ", ".join(f"{a}/{d}" for a, d in sorted(SUPPORTED_AUGMENTATION))
        raise ValueError(f"--train_augment {mode!r} currently supports only: {allowed}")


def augment_training_batch(
    batch: torch.Tensor, mode: str, dataset: str = "CIFAR10", P: int | None = None
) -> torch.Tensor:
                                                                                   

                                                                                
                                                                                 
                                                                              
                                                                             
                                          
       
    if mode == "none":
        return batch
    if mode not in {"flip", "flipcrop", "flip_partycrop"}:
        raise ValueError(f"unsupported train augmentation: {mode!r}")
    if dataset not in IMAGE_NORMALIZATION:
        raise ValueError(f"unsupported image dataset for train augmentation: {dataset!r}")
    if batch.ndim != 4 or batch.shape[1:] != (3, 32, 32):
        raise ValueError(
            f"{dataset} augmentation expects a batch shaped (N, 3, 32, 32), "
            f"got {tuple(batch.shape)}"
        )

    mean_values, std_values = IMAGE_NORMALIZATION[dataset]
    mean = batch.new_tensor(mean_values).view(1, 3, 1, 1)
    std = batch.new_tensor(std_values).view(1, 3, 1, 1)
    images = batch * std + mean

    if mode == "flipcrop":
        images = F.pad(images, (4, 4, 4, 4), mode="constant", value=0.0)
        count = images.shape[0]
        top = torch.randint(0, 9, (count,), device=batch.device)
        left = torch.randint(0, 9, (count,), device=batch.device)
        offsets = torch.arange(32, device=batch.device)
        rows = top[:, None] + offsets[None, :]
        cols = left[:, None] + offsets[None, :]
        batch_ids = torch.arange(count, device=batch.device)[:, None, None]
        crops = images.permute(0, 2, 3, 1)[
            batch_ids,
            rows[:, :, None],
            cols[:, None, :],
        ]
        images = crops.permute(0, 3, 1, 2).contiguous()
    elif mode == "flip_partycrop":
        if P is None:
            raise ValueError("flip_partycrop requires the party count P")
        P = int(P)
        height = images.shape[2]
        if P < 1 or P > height:
            raise ValueError(f"flip_partycrop requires 1 <= P <= {height}, got {P}")

                                                                            
                                                        
        piece = height // P
        party_heights = [piece] * (P - 1) + [piece + height % P]
        count = images.shape[0]
        top = torch.randint(0, 3, (count,), device=batch.device)
        left = torch.randint(0, 9, (count,), device=batch.device)
        batch_ids = torch.arange(count, device=batch.device)[:, None, None]
        cropped_parties = []
        row_start = 0
        for party_height in party_heights:
            party = images[:, :, row_start:row_start + party_height, :]
            row_start += party_height
            padded = F.pad(party, (4, 4, 1, 1), mode="constant", value=0.0)
            rows = top[:, None] + torch.arange(party_height, device=batch.device)[None, :]
            cols = left[:, None] + torch.arange(32, device=batch.device)[None, :]
            crops = padded.permute(0, 2, 3, 1)[
                batch_ids,
                rows[:, :, None],
                cols[:, None, :],
            ]
            cropped_parties.append(crops.permute(0, 3, 1, 2).contiguous())
        images = torch.cat(cropped_parties, dim=2)

    flip = torch.rand((images.shape[0],), device=batch.device) < 0.5
    images = torch.where(flip[:, None, None, None], images.flip(-1), images)
    return (images - mean) / std
