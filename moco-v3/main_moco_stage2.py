#!/usr/bin/env python

import argparse
import builtins
import math
import os
import random
import shutil
import time
import warnings
from functools import partial

import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.optim
import torch.multiprocessing as mp
import torch.utils.data
import torch.utils.data.distributed
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as torchvision_models
from torch.utils.tensorboard import SummaryWriter

import moco.builder
import moco.loader
import moco.optimizer

import vits


torchvision_model_names = sorted(name for name in torchvision_models.__dict__
    if name.islower() and not name.startswith("__")
    and callable(torchvision_models.__dict__[name]))

model_names = ['vit_small', 'vit_base', 'vit_conv_small', 'vit_conv_base'] + torchvision_model_names

parser = argparse.ArgumentParser(description='MoCo ImageNet Pre-Training (Stage 2)')
parser.add_argument('data', metavar='DIR',
                    help='path to dataset')
parser.add_argument('-a', '--arch', metavar='ARCH', default='resnet50',
                    choices=model_names,
                    help='model architecture: ' +
                        ' | '.join(model_names) +
                        ' (default: resnet50)')
parser.add_argument('-j', '--workers', default=32, type=int, metavar='N',
                    help='number of data loading workers (default: 32)')
parser.add_argument('--epochs', default=200, type=int, metavar='N',
                    help='Stage-1 total epochs (used only for momentum schedule)')
parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                    help='epoch to start from (will be overwritten by checkpoint)')
parser.add_argument('-b', '--batch-size', default=4096, type=int,
                    metavar='N',
                    help='global batch size over all GPUs')
parser.add_argument('--lr', '--learning-rate', default=0.6, type=float,
                    metavar='LR',
                    dest='lr',
                    help='base LR before scaling (unused in stage2 if resuming)')
parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                    help='optimizer momentum')
parser.add_argument('--wd', '--weight-decay', default=1e-6, type=float,
                    metavar='W',
                    dest='weight_decay',
                    help='weight decay (default: 1e-6)')
parser.add_argument('-p', '--print-freq', default=10, type=int,
                    metavar='N', help='print frequency')
parser.add_argument('--resume', default='', type=str, metavar='PATH',
                    help='checkpoint to resume from (required for stage2)')
parser.add_argument('--world-size', default=-1, type=int,
                    help='number of nodes for distributed training')
parser.add_argument('--rank', default=-1, type=int,
                    help='node rank for distributed training')
parser.add_argument('--dist-url', default='tcp://224.66.41.62:23456', type=str,
                    help='url used to set up distributed training')
parser.add_argument('--dist-backend', default='nccl', type=str,
                    help='distributed backend')
parser.add_argument('--seed', default=None, type=int,
                    help='random seed')
parser.add_argument('--gpu', default=None, type=int,
                    help='GPU id to use')
parser.add_argument('--multiprocessing-distributed', action='store_true',
                    help='use multi-processing distributed training')

# moco configs
parser.add_argument('--moco-dim', default=256, type=int,
                    help='feature dimension')
parser.add_argument('--moco-mlp-dim', default=4096, type=int,
                    help='hidden dimension in MLPs')
parser.add_argument('--moco-m', default=0.99, type=float,
                    help='momentum of updating momentum encoder')
parser.add_argument('--moco-m-cos', action='store_true',
                    help='use cosine schedule for moco momentum')
parser.add_argument('--moco-t', default=1.0, type=float,
                    help='softmax temperature')

# vit configs
parser.add_argument('--stop-grad-conv1', action='store_true',
                    help='stop-grad after first conv / patch embedding')

# optimizer + data
parser.add_argument('--optimizer', default='lars', type=str,
                    choices=['lars', 'adamw'],
                    help='optimizer')
parser.add_argument('--warmup-epochs', default=10, type=int, metavar='N',
                    help='warmup epochs (Stage-1; not used for LR in Stage-2)')
parser.add_argument('--crop-min', default=0.08, type=float,
                    help='minimum crop scale')

# stage-2 specific
parser.add_argument('--stage2-extra-epochs', default=100, type=int, metavar='N',
                    help='additional epochs to train from checkpoint')
parser.add_argument('--stage2-lr-mult', default=1.0, type=float,
                    help='multiply checkpoint LR by this factor for Stage-2')


def main():
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
        warnings.warn('Deterministic CUDNN is enabled; this may slow training.')

    if args.gpu is not None:
        warnings.warn('Using a specific GPU disables data parallelism')

    if args.dist_url == "env://" and args.world_size == -1:
        args.world_size = int(os.environ["WORLD_SIZE"])

    args.distributed = args.world_size > 1 or args.multiprocessing_distributed

    ngpus_per_node = torch.cuda.device_count()
    if args.multiprocessing_distributed:
        args.world_size = ngpus_per_node * args.world_size
        mp.spawn(main_worker, nprocs=ngpus_per_node, args=(ngpus_per_node, args))
    else:
        main_worker(args.gpu, ngpus_per_node, args)


def main_worker(gpu, ngpus_per_node, args):
    args.gpu = gpu

    # only rank 0 / gpu 0 prints
    if args.multiprocessing_distributed and (args.gpu != 0 or args.rank != 0):
        def print_pass(*_):
            pass
        builtins.print = print_pass

    if args.gpu is not None:
        print(f"Use GPU: {args.gpu} for training")

    if args.distributed:
        if args.dist_url == "env://" and args.rank == -1:
            args.rank = int(os.environ["RANK"])
        if args.multiprocessing_distributed:
            args.rank = args.rank * ngpus_per_node + gpu
        dist.init_process_group(backend=args.dist_backend,
                                init_method=args.dist_url,
                                world_size=args.world_size,
                                rank=args.rank)
        torch.distributed.barrier()

    # model
    print(f"=> creating model '{args.arch}'")
    if args.arch.startswith('vit'):
        model = moco.builder.MoCo_ViT(
            partial(vits.__dict__[args.arch], stop_grad_conv1=args.stop_grad_conv1, img_size=96, patch_size=6),
            args.moco_dim, args.moco_mlp_dim, args.moco_t)
    else:
        model = moco.builder.MoCo_ResNet(
            partial(torchvision_models.__dict__[args.arch],
                    zero_init_residual=True),
            args.moco_dim, args.moco_mlp_dim, args.moco_t)

    # scale LR by batch size (only relevant if we ever start from scratch)
    args.lr = args.lr * args.batch_size / 256

    if not torch.cuda.is_available():
        print('Using CPU (slow).')
    elif args.distributed:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        if args.gpu is not None:
            torch.cuda.set_device(args.gpu)
            model.cuda(args.gpu)
            args.batch_size = int(args.batch_size / args.world_size)
            args.workers = int((args.workers + ngpus_per_node - 1) / ngpus_per_node)
            model = torch.nn.parallel.DistributedDataParallel(
                model, device_ids=[args.gpu])
        else:
            model.cuda()
            model = torch.nn.parallel.DistributedDataParallel(model)
    elif args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        model = model.cuda(args.gpu)
        raise NotImplementedError("Only DistributedDataParallel is supported.")
    else:
        raise NotImplementedError("Only DistributedDataParallel is supported.")
    print(model)

    # optimizer
    if args.optimizer == 'lars':
        optimizer = moco.optimizer.LARS(
            model.parameters(), args.lr,
            weight_decay=args.weight_decay,
            momentum=args.momentum)
    elif args.optimizer == 'adamw':
        optimizer = torch.optim.AdamW(
            model.parameters(), args.lr,
            weight_decay=args.weight_decay)

    scaler = torch.cuda.amp.GradScaler()
    summary_writer = SummaryWriter() if args.rank == 0 else None

    # resume + Stage-2 LR setup
    stage2_lr = None
    if args.resume:
        if os.path.isfile(args.resume):
            print(f"=> loading checkpoint '{args.resume}'")
            if args.gpu is None:
                checkpoint = torch.load(args.resume)
            else:
                loc = f'cuda:{args.gpu}'
                checkpoint = torch.load(args.resume, map_location=loc)

            args.start_epoch = checkpoint['epoch']
            model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            scaler.load_state_dict(checkpoint['scaler'])
            print(f"=> loaded checkpoint '{args.resume}' (epoch {checkpoint['epoch']})")

            current_lr = optimizer.param_groups[0]['lr']
            stage2_lr = current_lr * args.stage2_lr_mult
            for pg in optimizer.param_groups:
                pg['lr'] = stage2_lr
            print(f"=> Stage-2 constant LR = {stage2_lr:.6e} "
                  f"for {args.stage2_extra_epochs} extra epochs "
                  f"(mult={args.stage2_lr_mult})")
        else:
            print(f"=> no checkpoint found at '{args.resume}'")
    else:
        warnings.warn("Stage-2 running without --resume; "
                      "using args.lr after scaling as constant LR.")
        stage2_lr = args.lr
        for pg in optimizer.param_groups:
            pg['lr'] = stage2_lr

    args.stage2_lr = stage2_lr

    cudnn.benchmark = True

    # data
    traindir = os.path.join(args.data, 'train')
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225])

    augmentation1 = [
        transforms.RandomResizedCrop(96, scale=(args.crop_min, 1.)),
        transforms.RandomApply([
            transforms.ColorJitter(0.4, 0.4, 0.2, 0.1)
        ], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.RandomApply([moco.loader.GaussianBlur([.1, 2.])], p=1.0),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize
    ]

    augmentation2 = [
        transforms.RandomResizedCrop(96, scale=(args.crop_min, 1.)),
        transforms.RandomApply([
            transforms.ColorJitter(0.4, 0.4, 0.2, 0.1)
        ], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.RandomApply([moco.loader.GaussianBlur([.1, 2.])], p=0.1),
        transforms.RandomApply([moco.loader.Solarize()], p=0.2),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize
    ]

    train_dataset = datasets.ImageFolder(
        traindir,
        moco.loader.TwoCropsTransform(
            transforms.Compose(augmentation1),
            transforms.Compose(augmentation2))
    )

    if args.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
    else:
        train_sampler = None

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        num_workers=args.workers,
        pin_memory=True,
        sampler=train_sampler,
        drop_last=True)

    # Stage-2: from start_epoch to start_epoch + stage2_extra_epochs - 1
    total_epochs = args.start_epoch + args.stage2_extra_epochs

    for epoch in range(args.start_epoch, total_epochs):
        if args.distributed:
            train_sampler.set_epoch(epoch)

        train(train_loader, model, optimizer, scaler, summary_writer, epoch, args)

        if (not args.multiprocessing_distributed) or \
           (args.multiprocessing_distributed and args.rank == 0):
            save_checkpoint({
                'epoch': epoch + 1,
                'arch': args.arch,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scaler': scaler.state_dict(),
            }, is_best=False, filename='checkpoint_%04d.pth.tar' % epoch)

    if args.rank == 0 and summary_writer is not None:
        summary_writer.close()


def train(train_loader, model, optimizer, scaler, summary_writer, epoch, args):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    learning_rates = AverageMeter('LR', ':.4e')
    losses = AverageMeter('Loss', ':.4e')
    progress = ProgressMeter(
        len(train_loader),
        [batch_time, data_time, learning_rates, losses],
        prefix=f"Epoch: [{epoch}]")

    model.train()

    end = time.time()
    iters_per_epoch = len(train_loader)
    moco_m = args.moco_m

    for i, (images, _) in enumerate(train_loader):
        data_time.update(time.time() - end)

        lr = adjust_learning_rate(optimizer, epoch + i / iters_per_epoch, args)
        learning_rates.update(lr)
        if args.moco_m_cos:
            moco_m = adjust_moco_momentum(epoch + i / iters_per_epoch, args)

        if args.gpu is not None:
            images[0] = images[0].cuda(args.gpu, non_blocking=True)
            images[1] = images[1].cuda(args.gpu, non_blocking=True)

        with torch.cuda.amp.autocast(True):
            loss = model(images[0], images[1], moco_m)

        losses.update(loss.item(), images[0].size(0))
        if args.rank == 0 and summary_writer is not None:
            summary_writer.add_scalar(
                "loss", loss.item(), epoch * iters_per_epoch + i)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            progress.display(i)


def save_checkpoint(state, is_best, filename='checkpoint.pth.tar'):
    torch.save(state, filename)
    if is_best:
        shutil.copyfile(filename, 'model_best.pth.tar')


class AverageMeter(object):
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'


def adjust_learning_rate(optimizer, epoch, args):
    """Stage-2: keep LR constant at args.stage2_lr."""
    lr = getattr(args, "stage2_lr", None)
    if lr is None:
        lr = optimizer.param_groups[0]['lr']
    for pg in optimizer.param_groups:
        pg['lr'] = lr
    return lr


def adjust_moco_momentum(epoch, args):
    """
    Stage-2: use the same cosine form as Stage-1,
    but clamp to 1.0 after args.epochs.
    """
    if epoch >= args.epochs:
        return 1.0
    m = 1. - 0.5 * (1. + math.cos(math.pi * epoch / args.epochs)) * (1. - args.moco_m)
    return m


if __name__ == '__main__':
    main()