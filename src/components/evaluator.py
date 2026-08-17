
import numpy as np
import torch


def compute_metrics(model, edge_index, train_user_items, test_user_items,
                    num_users, num_items, K=10, device="cpu"):
    model.eval()
    recall_list, precision_list, ndcg_list = [], [], []
    test_users = list(test_user_items.keys())

    with torch.no_grad():
        for start in range(0, len(test_users), 256):
            batch = test_users[start:start + 256]
            user_tensor = torch.tensor(batch, dtype=torch.long).to(device)
            scores = model.predict(edge_index, user_tensor)

            for i, user in enumerate(batch):
                train_items = list(train_user_items.get(user, set()))
                if train_items:
                    scores[i, train_items] = -float("inf")

                _, topk = torch.topk(scores[i], K)
                topk_items = set(topk.cpu().numpy().tolist())
                true_items = test_user_items[user]
                if not true_items:
                    continue

                hits = len(topk_items & true_items)
                recall_list.append(hits / len(true_items))
                precision_list.append(hits / K)

                dcg = 0.0
                for j, idx in enumerate(topk.cpu().numpy()):
                    if idx in true_items:
                        dcg += 1.0 / np.log2(j + 2)
                idcg = sum(1.0 / np.log2(j + 2) for j in range(min(len(true_items), K)))
                ndcg_list.append(dcg / idcg if idcg > 0 else 0)

    return (
        float(np.mean(recall_list)) if recall_list else 0.0,
        float(np.mean(precision_list)) if precision_list else 0.0,
        float(np.mean(ndcg_list)) if ndcg_list else 0.0,
    )
