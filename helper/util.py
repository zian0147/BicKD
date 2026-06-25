from __future__ import print_function

import torch
import numpy as np


def adjust_learning_rate_new(epoch, optimizer, LUT):
    """
    new learning rate schedule according to RotNet
    """
    lr = next((lr for (max_epoch, lr) in LUT if max_epoch > epoch), LUT[-1][1])
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def adjust_learning_rate(epoch, opt, optimizer):
    """Sets the learning rate to the initial LR decayed by decay rate every steep step"""
    steps = np.sum(epoch > np.asarray(opt.lr_decay_epochs))
    if steps > 0:
        new_lr = opt.learning_rate * (opt.lr_decay_rate ** steps)
        for param_group in optimizer.param_groups:
            param_group['lr'] = new_lr


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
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


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def update_best_class_accuracies(class_accuracies, best_class_accuracies):
    """
    Update the best accuracies for each class.

    Parameters:
    class_accuracies (list): The current accuracies for each class.
    best_class_accuracies (list): The best accuracies for each class recorded so far.

    Returns:
    list: Updated list of the best accuracies for each class.
    """
    if not best_class_accuracies:
        # If best_class_accuracies is empty, initialize it with the current accuracies
        return class_accuracies.copy()

    # Ensure both lists have the same length
    if len(class_accuracies) != len(best_class_accuracies):
        raise ValueError("The length of class_accuracies and best_class_accuracies must be the same.")

    # Update best_class_accuracies
    for i in range(len(class_accuracies)):
        if class_accuracies[i] > best_class_accuracies[i]:
            best_class_accuracies[i] = class_accuracies[i]

    return best_class_accuracies

if __name__ == '__main__':

    pass
