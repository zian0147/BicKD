"""
the general training framework
"""

from __future__ import print_function

import glob
import os
import argparse

from distiller_zoo import DistillKL
from helper.util import AverageMeter

import numpy as np
from tensorboardX import SummaryWriter
import torch
import torch.optim as optim
import torch.nn as nn
import torch.backends.cudnn as cudnn
import platform

from distiller_zoo.BicKD import BicKD
from models import model_dict

from dataset.cifar100 import get_cifar100_dataloaders
from helper.util import adjust_learning_rate, update_best_class_accuracies

from helper.loops import train_distill as train, validate_multiclass


def parse_option():

    parser = argparse.ArgumentParser('argument for training')

    parser.add_argument('--print_freq', type=int, default=100, help='print frequency')
    parser.add_argument('--tb_freq', type=int, default=500, help='tb frequency')
    parser.add_argument('--save_freq', type=int, default=40, help='save frequency')
    parser.add_argument('--batch_size', type=int, default=256, help='batch_size')  #256  200
    parser.add_argument('--num_workers', type=int, default=1, help='num of workers to use')
    parser.add_argument('--epochs', type=int, default=240, help='number of training epochs')   #240

    # optimization
    parser.add_argument('--learning_rate', type=float, default=0.05, help='learning rate')
    parser.add_argument('--lr_decay_epochs', type=str, default='150, 180, 210', help='where to decay lr, can be a list')  #150  180,210
    parser.add_argument('--lr_decay_rate', type=float, default=0.1, help='decay rate for learning rate')
    parser.add_argument('--weight_decay', type=float, default=5e-4, help='weight decay')
    parser.add_argument('--momentum', type=float, default=0.9, help='momentum')

    # dataset
    parser.add_argument('--dataset', type=str, default='cifar100', choices=['cifar100'], help='dataset')
    parser.add_argument('--num_classes', type=int, default=100, help='Number of classes')

    parser.add_argument('--volume', type=int, default=None, help='Total volume of balanced dataset, default as None')
    # model
    parser.add_argument('--model_s', type=str, default='resnet8',
                        choices=['resnet8', 'resnet14', 'resnet20', 'resnet32', 'resnet44', 'resnet56', 'resnet110',
                                 'resnet8x4', 'resnet32x4', 'wrn_16_1', 'wrn_16_2', 'wrn_40_1', 'wrn_40_2',
                                 'vgg8', 'vgg11', 'vgg13', 'vgg16', 'vgg19', 'ResNet50',
                                 'MobileNetV2', 'ShuffleV1', 'ShuffleV2', 'ResNet18'])
    parser.add_argument('--model_t', type=str, default='Resnet50')
    parser.add_argument('--path_t', type=str, default=None, help='teacher model snapshot')

    # distillation
    parser.add_argument('--distill', type=str, default='BicKD', choices=['BicKD'])   # add new methods here
    parser.add_argument('--trial', type=str, default='1', help='trial id')

    parser.add_argument('-r', '--gamma', type=float, default=1, help='weight for classification')
    parser.add_argument('-a', '--alpha', type=float, default=0, help='weight balance for KD')
    parser.add_argument('-b', '--beta', type=float, default=2, help='weight balance for other losses')
    # KL distillation
    parser.add_argument('--kd_T', type=float, default=4, help='temperature for KD distillation')

    # set warmup
    parser.add_argument('-wup', '--warmup', type=int, default=1, help='warmup epoches')
    # loss set for abilation study
    parser.add_argument('-set', '--loss_setting', type=int, default=2, help='set to add sth needed for setting')

    opt = parser.parse_args()

    # set different learning rate from these models
    if opt.model_s in ['MobileNetV2', 'ShuffleV1', 'ShuffleV2']:
        opt.learning_rate = 0.01

    # set the path according to the environment
    opt.model_path = '/path/to/my/student_model'
    opt.tb_path = './save/student_tensorboards'

    iterations = opt.lr_decay_epochs.split(',')
    opt.lr_decay_epochs = list([])
    for it in iterations:
        opt.lr_decay_epochs.append(int(it))

    opt.model_t = get_teacher_name(opt.path_t)

    opt.model_name = 'Ex:{}_S:{}_T:{}_{}_{}_Ep:{}_Lr:{}_volume:{}_r:{}_a:{}_b:{}'.format(
                                                                                            opt.model_s,
                                                                                            opt.model_t, opt.dataset,
                                                                                            opt.distill, opt.epochs,
                                                                                            opt.learning_rate,
                                                                                            opt.volume,
                                                                                            opt.gamma, opt.alpha, opt.beta
                                                                                            )

    opt.model_name += '_:{}'.format(opt.trial)
    print(opt.model_name)
    opt.tb_folder = os.path.join(opt.tb_path, opt.model_name)

    return opt


def get_teacher_name(model_path):
    """parse teacher name"""
    segments = model_path.split('/')[-2].split('_')
    if segments[0] != 'wrn':
        return segments[0]
    else:
        return segments[0] + '_' + segments[1] + '_' + segments[2]


def load_teacher(model_path, n_cls, opt):
    print('==> loading teacher model')
    model_t = get_teacher_name(model_path)
    device = torch.device('cuda:0')
    # print(model_t)
    if opt.dataset == 'cifar100':
        model = model_dict[model_t](num_classes=n_cls)
        model.load_state_dict(torch.load(model_path)['model'])
    else:
        raise NotImplementedError(opt.dataset)
    print('==> done')
    return model


def main():
    best_acc = 0
    best_acc_5 = 0

    opt = parse_option()
    # create folders if not exist
    os.makedirs(opt.model_path, exist_ok=True)
    os.makedirs(opt.tb_path, exist_ok=True)
    if not os.path.isdir(opt.tb_folder):
        os.makedirs(opt.tb_folder)

    opt.save_folder = os.path.join(opt.model_path, opt.model_name)
    if not os.path.isdir(opt.save_folder):
        os.makedirs(opt.save_folder)
    # print(opt.dataset)
    # tensorboard logger
    logger = SummaryWriter(opt.tb_folder)

    # 检查是否已经训练完成
    final_checkpoint = os.path.join(opt.save_folder, '{}_best_acc.txt'.format(opt.model_s))
    if os.path.exists(final_checkpoint):
        print("distill：{}， teacher：{}, student:{}, training always finished！".format(opt.distill, opt.model_t, opt.model_s))
        return

    # dataloader
    if opt.dataset == 'cifar100':
        train_loader, val_loader, n_data = get_cifar100_dataloaders(batch_size=opt.batch_size,
                                                                    num_workers=opt.num_workers,
                                                                    is_instance=True,
                                                                    volume=opt.volume)
        n_cls = 100
    else:
        raise NotImplementedError(opt.dataset)

    # model
    model_t = load_teacher(opt.path_t, n_cls, opt)

    if opt.dataset == 'cifar100':
        model_s = model_dict[opt.model_s](num_classes=n_cls)

    model_t.eval()
    model_s.eval()

    module_list = nn.ModuleList([])
    module_list.append(model_s)
    trainable_list = nn.ModuleList([])
    trainable_list.append(model_s)

    criterion_cls = nn.CrossEntropyLoss()
    # standard set for logit
    criterion_div = DistillKL(opt.kd_T)

    if opt.distill == 'BicKD':  # the proposed method in the paper
        criterion_kd = BicKD(opt.warmup, opt.loss_setting)
    else:
        raise NotImplementedError(opt.distill)

    criterion_list = nn.ModuleList([])
    criterion_list.append(criterion_cls)  # classification loss
    criterion_list.append(criterion_div)  # KL divergence loss, original knowledge distillation
    criterion_list.append(criterion_kd)  # other knowledge distillation loss

    # optimizer
    optimizer = optim.SGD(trainable_list.parameters(),
                          lr=opt.learning_rate,
                          momentum=opt.momentum,
                          weight_decay=opt.weight_decay)

    # append teacher after optimizer to avoid weight_decay
    module_list.append(model_t)

    if torch.cuda.is_available():
        module_list.cuda()
        criterion_list.cuda()
        cudnn.benchmark = True

    # validate teacher accuracy
    teacher_acc, _, _, _ = validate_multiclass(val_loader, model_t, criterion_cls, opt)
    print('teacher accuracy: ', teacher_acc)
    best_class_accuracies = list(0. for i in range(opt.num_classes))


    test_classwise_all = []
    batch_times = AverageMeter()
    # routine
    for epoch in range(1, opt.epochs + 1):
        adjust_learning_rate(epoch, opt, optimizer)
        print("==> training... distill:{}, teacher:{}, student:{}, trial:{}".format(opt.distill, opt.model_t, opt.model_s, opt.trial))

        train_acc, train_loss = train(epoch, train_loader, module_list, criterion_list, optimizer, opt)

        logger.add_scalar('train_acc', train_acc, epoch)
        logger.add_scalar('train_loss/total', train_loss[0], epoch)
        logger.add_scalar('train_loss/cls', train_loss[1], epoch)
        logger.add_scalar('train_loss/div', train_loss[2], epoch)
        logger.add_scalar('train_loss/kd', train_loss[3], epoch)

        test_acc, test_acc_top5, test_loss, test_classwise_list = validate_multiclass(val_loader, model_s,
                                                                                      criterion_cls, opt)

        logger.add_scalar('test_acc', test_acc, epoch)
        logger.add_scalar('test_loss', test_loss, epoch)
        logger.add_scalar('test_acc_top5', test_acc_top5, epoch)
        test_classwise_all.append(test_classwise_list)


        # save the best model
        if test_acc > best_acc:
            best_acc = test_acc
            state = {
                'epoch': epoch,
                'model': model_s.state_dict(),
                'best_acc': best_acc,
                # 'optimizer': optimizer.state_dict()
            }
            save_file = os.path.join(opt.save_folder, '{}_best.pth'.format(opt.model_s))
            print('saving the best model!')
            torch.save(state, save_file)
        if test_acc_top5 > best_acc_5:
            best_acc_5 = test_acc_top5
        best_class_accuracies = update_best_class_accuracies(test_classwise_list, best_class_accuracies)

        # regular saving
        if epoch % opt.save_freq == 0:
            print('==> Saving...')
            state = {
                'epoch': epoch,
                'model': model_s.state_dict(),
                'accuracy': test_acc,
            }
            save_file = os.path.join(opt.save_folder, 'ckpt_epoch_{epoch}.pth'.format(epoch=epoch))
            torch.save(state, save_file)

    # This best accuracy is only for printing purpose.
    # The results reported in the paper/README is from the last epoch.
    print('best accuracy:{}, best Top-5 accuracy:{}', best_acc, best_acc_5)
    save_file = os.path.join(opt.save_folder, '{}_best_acc.txt'.format(opt.model_s))
    with open(save_file, 'w') as f:
        f.write(str(best_acc))
        f.write(str(best_acc_5))
        f.write(str(best_class_accuracies))
        f.write(str(batch_times.avg))

    save_file = os.path.join(opt.save_folder, '{}_classwise_acc.txt'.format(opt.model_s))
    with open(save_file, 'w') as f:
        f.write(str(test_classwise_all))

    # save model
    state = {
        'opt': opt,
        'model': model_s.state_dict(),
    }
    save_file = os.path.join(opt.save_folder, '{}_last.pth'.format(opt.model_s))
    torch.save(state, save_file)


if __name__ == '__main__':
    main()
