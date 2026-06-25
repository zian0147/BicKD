from __future__ import print_function
import torch
import torch.nn as nn
import torch.nn.functional as F
import random

def zscore(pre, dim=1):
    tmp = pre
    pre = torch.nn.functional.normalize(tmp, dim=1)
    return pre



'''
The s_pre and t_pre are soft labels that are zscored, so in order to compute the correlation of the soft labels, 
 we only need to compute the inner product
'''


def row_da_zscore(s_pre, t_pre, label):
    # first we calculate a matrix indicate the difference of the classes. On i,j, if y_i  is not equal to y_j, it's setted to 1, otherwise 0.
    b = label.shape[0]
    diff_class_matrix = (label.unsqueeze(0).expand(b, -1) != label.unsqueeze(1).expand(-1, b)).int()
    # here we compute the inner product which is the correlation.
    inner_product_matrix = torch.mm(s_pre, torch.t(t_pre))
    result = diff_class_matrix * inner_product_matrix
    num_diff = (diff_class_matrix == 1).sum()
    return 1 - result.sum() / num_diff


def off_diagonal(x):
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


'''
Here we compute the correlations on the columns. the s_pre and t_pre are transposed, zscored matrix. So we also compute the inner product.
numbers on the diagnal are same class, otherwise is not.
'''


def col_da_zscore(s_pre, t_pre):
    inner_product_matrix = torch.mm(s_pre, torch.t(t_pre))
    col_same = 1 - torch.diag(inner_product_matrix).mean()
    col_diff = 1 - off_diagonal(inner_product_matrix).mean()
    return col_same, col_diff


'''
Here we compute the l1 on columns, therefore it accept origin soft labels matrix.
'''


def col_same_l1(s_pre, t_pre):
    l1_distance = torch.norm(s_pre - t_pre, p=1, dim=0)
    return l1_distance.mean()


class BicKD(nn.Module):
    """Test Loss"""

    def __init__(self, warmup=1, loss_set=0):
        super(BicKD, self).__init__()
        self.warmup = warmup  # 20
        self.loss_set = loss_set  # 0:SC(soa+kl) 1:CC(coa+l1) 2:both 3:Soa(row_ot) 4:Coa(col_ot)

    def forward(self, student_prediction, teacher_prediction, epoch, label):

        s_pre = F.softmax(student_prediction, dim=1)
        t_pre = F.softmax(teacher_prediction, dim=1)
        s_row_zscore = zscore(s_pre)
        t_row_zscore = zscore(t_pre)
        s_col_zscore = zscore(torch.t(s_pre))
        t_col_zscore = zscore(torch.t(t_pre))

        row_non_loss = row_da_zscore(s_row_zscore, t_row_zscore, label)  # This

        row_loss = - row_non_loss  # This
        if self.loss_set in [1, 4]:  # soa
            row_loss = 0
        col_same_loss = col_same_l1(s_pre, t_pre)  # This
        _, col_non_loss = col_da_zscore(s_col_zscore, t_col_zscore)  # This
        if self.loss_set in [0, 3]:  # coa
            col_non_loss = 0
        if self.loss_set in [0, 3, 4]:  # l1
            col_same_loss = 0
        col_loss = col_same_loss - col_non_loss

        return min(epoch / self.warmup, 1.0) * (col_loss + row_loss)

