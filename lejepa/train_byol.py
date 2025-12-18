import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.datasets import ImageFolder
import timm
import os
import argparse
import datetime
from accelerate import Accelerator
from accelerate.utils import set_seed
from byol import BYOL, loss_fn
import tqdm

class SIGReg(nn.Module):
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

class BYOLWithSigReg(BYOL):
    def forward(
        self,
        x,
        return_embedding = False,
        return_projection = True
    ):
        assert not (self.training and x.shape[0] == 1), 'you must have greater than 1 sample when training, due to the batchnorm in the projection layer'

        if return_embedding:
            return self.online_encoder(x, return_projection = return_projection)

        image_one, image_two = self.augment1(x), self.augment2(x)

        images = torch.cat((image_one, image_two), dim = 0)

        online_projections, _ = self.online_encoder(images)
        online_predictions = self.online_predictor(online_projections)

        online_pred_one, online_pred_two = online_predictions.chunk(2, dim = 0)

        with torch.no_grad():
            target_encoder = self._get_target_encoder() if self.use_momentum else self.online_encoder

            target_projections, _ = target_encoder(images)
            target_projections = target_projections.detach()

            target_proj_one, target_proj_two = target_projections.chunk(2, dim = 0)

        loss_one = loss_fn(online_pred_one, target_proj_two.detach())
        loss_two = loss_fn(online_pred_two, target_proj_one.detach())

        loss = loss_one + loss_two
        return loss.mean(), online_projections

# Wrapper to provide 'avgpool' layer and ensure compatibility with BYOL hook
class ViTWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        # Identity layer named 'avgpool' to satisfy the hook requirement
        self.avgpool = nn.Identity()
        
    def forward(self, x):
        x = self.model(x)
        x = self.avgpool(x)
        return x

class SimpleDataset(torch.utils.data.Dataset):
    def __init__(self, root, split="train", V=1):
        self.V = V
        # Assuming the structure [replace with your own data set path]/train
        # root should be [replace with your own data set path]
        target_dir = os.path.join(root, "train")
        if not os.path.exists(target_dir):
            # Fallback to root if train doesn't exist, or raise error
            if os.path.exists(os.path.join(root, "n01440764")): # Check if root is the dataset dir itself
                 target_dir = root
            elif not os.path.exists(target_dir):
                 # Try to be robust based on train_lejepa's path
                 pass 
        
        self.ds = ImageFolder(target_dir)
        self.transform = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
        ])

    def __getitem__(self, i):
        img, _ = self.ds[i]
        return self.transform(img)

    def __len__(self):
        return len(self.ds)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--bs", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--data_path", type=str, default="[replace with your own data set path]")
    parser.add_argument("--image_size", type=int, default=96)
    parser.add_argument("--use_sigreg", action="store_true")
    parser.add_argument("--lamb", type=float, default=0.001)
    args = parser.parse_args()

    accelerator = Accelerator(log_with="wandb")
    set_seed(42)

    if accelerator.is_main_process:
        print(f"Training BYOL with ViT-Base, image size {args.image_size}")

    # Create ViT model
    # vit_base_patch8_224 with img_size 96
    vit = timm.create_model(
        "vit_base_patch8_224",
        pretrained=False,
        num_classes=0, # Returns features
        img_size=args.image_size,
    )
    
    model = ViTWrapper(vit)
    model = model.to(accelerator.device)

    # BYOL Learner
    BYOLClass = BYOLWithSigReg if args.use_sigreg else BYOL
    learner = BYOLClass(
        model,
        image_size = args.image_size,
        hidden_layer = 'avgpool',
        projection_size = 256,
        projection_hidden_size = 4096,
        moving_average_decay = 0.99
    )

    sigreg = None
    if args.use_sigreg:
        sigreg = SIGReg().to(accelerator.device)

    # Optimizer
    opt = torch.optim.Adam(learner.parameters(), lr=args.lr)

    # Dataset & Loader
    train_ds = SimpleDataset(args.data_path, image_size=args.image_size)
    train_loader = DataLoader(
        train_ds, 
        batch_size=args.bs, 
        shuffle=True, 
        drop_last=True, 
        num_workers=8,
        pin_memory=True
    )

    # Prepare with Accelerator
    learner, opt, train_loader = accelerator.prepare(learner, opt, train_loader)

    # Initialize logging
    ckpt_dir = ""
    if accelerator.is_main_process:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        if args.use_sigreg:
            ckpt_dir = f"checkpoints_byol_sigreg_{timestamp}"
        else:
            ckpt_dir = f"checkpoints_byol_{timestamp}"

        config_dict = vars(args)
        config_dict["checkpoint_dir"] = ckpt_dir

        accelerator.init_trackers(
            project_name="BYOL_ViT", 
            config=config_dict,
            init_kwargs={"wandb": {"entity": "hu_zijin"}}
        )

    # Training Loop
    for epoch in range(args.epochs):
        learner.train()
        
        if accelerator.is_main_process:
            pbar = tqdm.tqdm(train_loader, desc=f"Epoch {epoch}")
        else:
            pbar = train_loader

        for images in pbar:
            with accelerator.autocast():
                if args.use_sigreg:
                    byol_loss, proj = learner(images)
                    # proj is (2B, D), reshape to (B, 2, D)
                    proj_reshaped = proj.view(2, -1, proj.size(-1)).transpose(0, 1)
                    sigreg_loss = sigreg(proj_reshaped)
                    loss = byol_loss*(1 - args.lamb) + sigreg_loss * args.lamb
                else:
                    loss = learner(images)

            opt.zero_grad()
            accelerator.backward(loss)
            opt.step()
            
            # Update moving average of target encoder
            if hasattr(learner, "update_moving_average"):
                learner.update_moving_average()
            elif hasattr(learner, "module"):
                learner.module.update_moving_average()

            if accelerator.is_main_process:
                log_dict = {"train/loss": loss.item()}
                if args.use_sigreg:
                    log_dict.update({
                        "train/byol_loss": byol_loss.item(),
                        "train/sigreg_loss": sigreg_loss.item(),
                    })
                accelerator.log(log_dict)
                if isinstance(pbar, tqdm.tqdm):
                    pbar.set_postfix(loss=loss.item())

        # Save checkpoint
        if accelerator.is_main_process and (epoch + 1) % 10 == 0:
            os.makedirs(ckpt_dir, exist_ok=True)
            unwrapped_model = accelerator.unwrap_model(learner)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": unwrapped_model.state_dict(),
                    "optimizer_state_dict": opt.state_dict(),
                },
                f"{ckpt_dir}/checkpoint_epoch_{epoch+1}.pth",
            )

    accelerator.end_training()

if __name__ == "__main__":
    main()
