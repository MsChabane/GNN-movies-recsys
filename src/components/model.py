
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import degree


class LightGCNConv(MessagePassing):
    def __init__(self):
        super().__init__(aggr="add")

    def forward(self, x, edge_index):
        row, col = edge_index
        deg = degree(col, x.size(0), dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
        return self.propagate(edge_index, x=x, norm=norm)

    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j


class LightGCN(nn.Module):
    def __init__(self, num_users, num_items, embedding_dim=64, num_layers=3):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers

        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.convs = nn.ModuleList([LightGCNConv() for _ in range(num_layers)])

        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)

    def get_all_embeddings(self, edge_index):
        x = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        all_emb = [x]
        for conv in self.convs:
            x = conv(x, edge_index)
            all_emb.append(x)
        final = torch.stack(all_emb, dim=0).mean(dim=0)
        return final[: self.num_users], final[self.num_users:]

    def forward(self, edge_index, users, pos_items, neg_items):
        user_emb, item_emb = self.get_all_embeddings(edge_index)
        u = user_emb[users]
        p = item_emb[pos_items]
        n = item_emb[neg_items]
        u0 = self.user_embedding(users)
        p0 = self.item_embedding(pos_items)
        n0 = self.item_embedding(neg_items)
        return u, p, n, u0, p0, n0

    def predict(self, edge_index, users):
        user_emb, item_emb = self.get_all_embeddings(edge_index)
        return torch.matmul(user_emb[users], item_emb.T)


def bpr_loss(u, p, n, u0, p0, n0, reg_weight=1e-5):
    pos_scores = (u * p).sum(dim=1)
    neg_scores = (u * n).sum(dim=1)
    bpr = -F.logsigmoid(pos_scores - neg_scores).mean()
    reg = reg_weight * (u0.norm(2).pow(2) + p0.norm(2).pow(2) + n0.norm(2).pow(2)) / u0.shape[0]
    return bpr + reg
