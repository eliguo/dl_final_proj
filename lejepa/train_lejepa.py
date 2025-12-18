import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import v2
from torchvision.datasets import ImageFolder
import timm, wandb, hydra, tqdm
import os
from omegaconf import DictConfig
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torchvision.ops import MLP
from accelerate import Accelerator
from accelerate.utils import set_seed

class SIGReg(torch.nn.Module):
    def __init__(self, knots=17):
        super().__init__()
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        A = torch.randn(proj.size(-1), 256, device=proj.device)
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


class ViTEncoder(nn.Module):
    def __init__(self, proj_dim=128):
        super().__init__()
        # User requested vit b patch size 8
        self.backbone = timm.create_model(
            "vit_base_patch8_224",
            pretrained=False,
            num_classes=0, # We want features
            drop_path_rate=0.1,
            img_size=96, 
        )
        # vit_base usually has embed_dim=768
        self.proj = MLP(768, [2048, 2048, proj_dim], norm_layer=nn.BatchNorm1d)

    def forward(self, x):
        N, V = x.shape[:2]
        x_flat = x.flatten(0, 1)
        emb = self.backbone(x_flat)
        return emb, self.proj(emb).reshape(N, V, -1).transpose(0, 1)


class LocalDataset(torch.utils.data.Dataset):
    def __init__(self, root, split="train", V=1):
        self.V = V
        # root should be [replace with your own data set path]
        # We assume standard structure: root/train/class/image.jpg
        target_dir = os.path.join(root, "train")
        if not os.path.exists(target_dir):
             # Fallback if structure is different or we are in validation and it doesn't exist
             # But for now let's assume train exists.
             # If split is validation and it doesn't exist, we might want to use train or fail.
             # Given the user prompt, let's just use train dir for both if validation missing.
             if split == "validation":
                 target_dir = os.path.join(root, "train")
             else:
                 raise FileNotFoundError(f"Directory {target_dir} not found")

        self.ds = ImageFolder(target_dir)
        
        self.aug = v2.Compose(
            [
                v2.RandomResizedCrop(96, scale=(0.08, 1.0)), 
                v2.RandomApply([v2.ColorJitter(0.8, 0.8, 0.8, 0.2)], p=0.8),
                v2.RandomGrayscale(p=0.2),
                v2.RandomApply([v2.GaussianBlur(kernel_size=7, sigma=(0.1, 2.0))]),
                v2.RandomApply([v2.RandomSolarize(threshold=128)], p=0.2),
                v2.RandomHorizontalFlip(),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.test = v2.Compose(
            [
                v2.Resize(96), 
                v2.CenterCrop(96), 
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __getitem__(self, i):
        img, label = self.ds[i]
        img = img.convert("RGB")
        transform = self.aug if self.V > 1 else self.test
        return torch.stack([transform(img) for _ in range(self.V)]), label

    def __len__(self):
        return len(self.ds)

@hydra.main(version_base=None, config_path=".", config_name="config")
def main(cfg: DictConfig):
    accelerator = Accelerator(log_with="wandb")
    
    effective_batch_size = cfg.bs * accelerator.num_processes * accelerator.gradient_accumulation_steps
    if accelerator.is_main_process:
        print(f"Effective batch size: {effective_batch_size}")

    # modules and loss
    net = ViTEncoder(proj_dim=cfg.proj_dim)
    num_params = sum(p.numel() for p in net.parameters())
    if accelerator.is_main_process:
        print(f"Number of parameters: {num_params}")

    run_config = dict(cfg)
    run_config["effective_batch_size"] = effective_batch_size
    run_config["num_params"] = num_params

    accelerator.init_trackers(
        project_name="LeJEPA", 
        config=run_config, 
        init_kwargs={"wandb": {"entity": cfg.get("entity")}}
    )
    set_seed(0)

    data_path = "[replace with your own data set path]"
    train_ds = LocalDataset(data_path, "train", V=cfg.V)
    # Use train data for validation as well if validation folder missing, handled in LocalDataset
    test_ds = LocalDataset(data_path, "validation", V=1) 
    
    train = DataLoader(
        train_ds, batch_size=cfg.bs, shuffle=True, drop_last=True, num_workers=8
    )
    test = DataLoader(test_ds, batch_size=256, num_workers=8)

    sigreg = SIGReg().to(accelerator.device)
    # Optimizer and scheduler
    g1 = {"params": net.parameters(), "lr": cfg.lr, "weight_decay": 5e-2}
    opt = torch.optim.AdamW([g1])
    warmup_steps = len(train)
    total_steps = len(train) * cfg.epochs
    s1 = LinearLR(opt, start_factor=0.01, total_iters=warmup_steps)
    s2 = CosineAnnealingLR(opt, T_max=total_steps - warmup_steps, eta_min=1e-3)
    scheduler = SequentialLR(opt, schedulers=[s1, s2], milestones=[warmup_steps])

    net, opt, train, test, scheduler = accelerator.prepare(
        net, opt, train, test, scheduler
    )

    # Training
    for epoch in range(cfg.epochs):
        net.train()
        if accelerator.is_main_process:
            pbar = tqdm.tqdm(train, total=len(train))
        else:
            pbar = train
            
        for vs, _ in pbar:
            with accelerator.autocast():
                emb, proj = net(vs)
                inv_loss = (proj.mean(0) - proj).square().mean()
                sigreg_loss = sigreg(proj)
                lejepa_loss = sigreg_loss * cfg.lamb + inv_loss * (1 - cfg.lamb)
                loss = lejepa_loss

            opt.zero_grad()
            accelerator.backward(loss)
            opt.step()
            scheduler.step()
            
            if accelerator.is_main_process:
                accelerator.log(
                    {
                        "train/lejepa": lejepa_loss.item(),
                        "train/sigreg": sigreg_loss.item(),
                        "train/inv": inv_loss.item(),
                    }
                )

        # Evaluation
        net.eval()
        val_loss = 0
        with torch.inference_mode():
            for vs, _ in test:
                with accelerator.autocast():
                    _, proj = net(vs)
                    inv_loss = (proj.mean(0) - proj).square().mean()
                    sigreg_loss = sigreg(proj)
                    batch_loss = (sigreg_loss * cfg.lamb + inv_loss * (1 - cfg.lamb))
                    all_losses = accelerator.gather(batch_loss)
                    val_loss += all_losses.mean().item()
        
        if accelerator.is_main_process:
            accelerator.log({"test/loss": val_loss / len(test), "test/epoch": epoch})

            if (epoch + 1) % 10 == 0:
                os.makedirs("checkpoints", exist_ok=True)
                unwrapped_net = accelerator.unwrap_model(net)
                torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": unwrapped_net.state_dict(),
                    "optimizer_state_dict": opt.state_dict(),
                },
                f"checkpoints/checkpoint_epoch_{epoch+1}.pth",
            )
    accelerator.end_training()


if __name__ == "__main__":
    main()
