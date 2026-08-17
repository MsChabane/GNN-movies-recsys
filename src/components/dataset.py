
import numpy as np
import torch


def sample_negative(user_idx, train_user_items, num_items):
    neg = np.random.randint(0, num_items)
    while neg in train_user_items.get(user_idx, set()):
        neg = np.random.randint(0, num_items)
    return neg


class BPRDataset(torch.utils.data.Dataset):
    def __init__(self, train_pos_df, train_user_items, num_items):
        self.users = train_pos_df["user_idx"].values
        self.pos_items = train_pos_df["movie_idx"].values
        self.train_user_items = train_user_items
        self.num_items = num_items

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        user = int(self.users[idx])
        pos_item = int(self.pos_items[idx])
        neg_item = sample_negative(user, self.train_user_items, self.num_items)
        return user, pos_item, neg_item
