from __future__ import print_function, division

import sys
import time
import os

os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
import torch

from .util import AverageMeter, accuracy
from torch.cuda.amp import autocast, GradScaler

# from distiller_zoo.KD import DistillKL


def train_vanilla(epoch, train_loader, model, criterion, optimizer, opt):
    """vanilla training"""
    model.train()

    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    end = time.time()
    scaler = GradScaler()
    for idx, (input, target) in enumerate(train_loader):
        data_time.update(time.time() - end)

        # input = input.float()
        if torch.cuda.is_available():
            input = input.cuda()
            target = target.cuda()
        # print(input.shape)
        # print(target.shape)
        optimizer.zero_grad()
        # ===================forward=====================
        with autocast():
            output = model(input)
            # print("check shape of outputs")
            # print(output.shape)
            loss = criterion(output, target)

        acc1, acc5 = accuracy(output, target, topk=(1, 5))
        losses.update(loss.item(), input.size(0))
        top1.update(acc1[0], input.size(0))
        top5.update(acc5[0], input.size(0))

        # ===================backward=====================
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        # optimizer.zero_grad()
        # loss.backward()
        # optimizer.step()

        # ===================meters=====================
        batch_time.update(time.time() - end)
        end = time.time()

        # tensorboard logger
        pass

        # print info
        if idx % opt.print_freq == 0:
            print('Epoch: [{0}][{1}/{2}]\t'
                  'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                  'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                  'Acc@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                  'Acc@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                epoch, idx, len(train_loader), batch_time=batch_time,
                data_time=data_time, loss=losses, top1=top1, top5=top5))
            sys.stdout.flush()

    print(' * Acc@1 {top1.avg:.3f} Acc@5 {top5.avg:.3f}'
          .format(top1=top1, top5=top5))

    return top1.avg, losses.avg


def train_distill(epoch, train_loader, module_list, criterion_list, optimizer, opt):
    """One epoch distillation"""
    # set modules as train()
    for module in module_list:
        module.train()
    # set teacher as eval()
    module_list[-1].eval()

    if opt.distill == 'abound':
        module_list[1].eval()
    elif opt.distill == 'factor':
        module_list[2].eval()

    criterion_cls = criterion_list[0]
    criterion_div = criterion_list[1]
    criterion_kd = criterion_list[2]

    model_s = module_list[0]
    model_t = module_list[-1]

    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    losses_ce = AverageMeter()
    losses_kl = AverageMeter()
    losses_kd = AverageMeter()

    scaler = torch.cuda.amp.GradScaler()
    for idx, data in enumerate(train_loader):
        input, target, index = data

        input = input.float()
        if torch.cuda.is_available():
            input = input.cuda()
            target = target.cuda()

        # ===================forward=====================
        preact = False
        if opt.distill in ['abound']:
            preact = True
        with torch.cuda.amp.autocast():
            feat_s, logit_s = model_s(input, is_feat=True, preact=preact)
            with torch.no_grad():
                feat_t, logit_t = model_t(input, is_feat=True, preact=preact)


        # cls + kl div
        logit_s = logit_s.float()
        logit_t = logit_t.float()

        loss_cls = criterion_cls(logit_s, target)
        loss_div = criterion_div(logit_s, logit_t)

        # other kd beyond KL divergence
        if opt.distill in ['BicKD']:
            loss_kd = criterion_kd(logit_s, logit_t, epoch, target)

        else:
            raise NotImplementedError(opt.distill)

        loss = opt.gamma * loss_cls + opt.alpha * loss_div + opt.beta * loss_kd

        if not torch.isfinite(loss):
            print(f"[ERROR] NaN loss at epoch {epoch} ...")
            return None, None

        acc1, acc5 = accuracy(logit_s, target, topk=(1, 5))
        losses.update(loss.item(), input.size(0))
        top1.update(acc1[0], input.size(0))
        top5.update(acc5[0], input.size(0))

        losses_ce.update(loss_cls.item(), input.size(0))
        losses_kl.update(loss_div.item() if hasattr(loss_div, "item") else 0.0, input.size(0))
        losses_kd.update(loss_kd.item() if hasattr(loss_kd, "item") else 0.0, input.size(0))

        # ===================backward=====================
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        # ⭐⭐ 改动 #3 —— step 用 scaler.step + update ⭐⭐
        scaler.step(optimizer)
        scaler.update()

        # loss.backward()
        # optimizer.step()

        # ===================meters=====================

        # print info
        if idx % opt.print_freq == 0:
            print('Epoch: [{0}][{1}/{2}]\t'
                  'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                  'Acc@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                  'Acc@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                epoch, idx, len(train_loader), loss=losses, top1=top1, top5=top5))
            print('ce_loss: {:.4f} kl_loss(div): {:.4f} kd_loss: {:.4f}'.format(float(loss_cls), float(loss_div), float(loss_kd)))
            sys.stdout.flush()

    print(' * Epoch: [{0}]  Acc@1 {top1.avg:.3f} Acc@5 {top5.avg:.3f}'
          .format(epoch, top1=top1, top5=top5))
    losses_list = [losses.avg, losses_ce.avg, losses_kl.avg, losses_kd.avg]

    return top1.avg, losses_list


def validate(val_loader, model, criterion, opt):
    """validation"""
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    # switch to evaluate mode
    model.eval()

    with torch.no_grad():
        end = time.time()
        for idx, (input, target) in enumerate(val_loader):

            input = input.float()
            if torch.cuda.is_available():
                input = input.cuda()
                target = target.cuda()

            # compute output
            output = model(input)
            loss = criterion(output, target)

            # measure accuracy and record loss
            acc1, acc5 = accuracy(output, target, topk=(1, 5))
            losses.update(loss.item(), input.size(0))
            top1.update(acc1[0], input.size(0))
            top5.update(acc5[0], input.size(0))

            if idx % opt.print_freq == 0:
                print('Test: [{0}/{1}]\t'
                      'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                      'Acc@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                      'Acc@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                    idx, len(val_loader), loss=losses,
                    top1=top1, top5=top5))

        print(' * Acc@1 {top1.avg:.3f} Acc@5 {top5.avg:.3f}'
              .format(top1=top1, top5=top5))

    return top1.avg, top5.avg, losses.avg


def validate_multiclass(val_loader, model, criterion, opt):
    """validation"""
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    # class_accuracies = [AverageMeter() for _ in range(opt.num_classes)]

    # Initialize counters for each class
    class_correct = list(0. for i in range(opt.num_classes))
    class_total = list(0. for i in range(opt.num_classes))

    # switch to evaluate mode
    model.eval()

    with torch.no_grad():
        for idx, (input, target) in enumerate(val_loader):
            input = input.float()
            if torch.cuda.is_available():
                input = input.cuda()
                target = target.cuda()

            # compute output
            output = model(input)
            loss = criterion(output, target)

            # measure accuracy and record loss
            acc1, acc5 = accuracy(output, target, topk=(1, 5))
            losses.update(loss.item(), input.size(0))
            top1.update(acc1[0], input.size(0))
            top5.update(acc5[0], input.size(0))

            # Class-wise accuracy
            _, predicted = torch.max(output, 1)
            c = (predicted == target)#.squeeze()
            for i in range(target.size(0)):
                # label = target[i]
                label = int(target[i].item())
                class_correct[label] += c[i].item()
                class_total[label] += 1

            if idx % opt.print_freq == 0:
                print('Test: [{0}/{1}]\t'
                      'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                      'Acc@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                      'Acc@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                    idx, len(val_loader), loss=losses,
                    top1=top1, top5=top5))

        print(' * Acc@1 {top1.avg:.3f} Acc@5 {top5.avg:.3f}'.format(top1=top1, top5=top5))

        # Calculate and print class-wise accuracies
        class_accuracies = []
        for i in range(opt.num_classes):
            if class_total[i] > 0:
                accuracy_class = 100 * class_correct[i] / class_total[i]
                class_accuracies.append(accuracy_class)
                # print('Accuracy of class %d : %.2f %%' % (i, accuracy_class))

    return top1.avg, top5.avg, losses.avg, class_accuracies
