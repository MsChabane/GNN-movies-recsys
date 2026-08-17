
import os
import torch
import pandas as pd
import matplotlib.pyplot as plt
from src.utils.common import load_pickle, load_json, save_json, set_seed, get_device
from src.components.model import LightGCN, bpr_loss
from src.components.dataset import BPRDataset
from src.components.evaluator import compute_metrics


class Trainer:
    def __init__(self, config):
        self.config = config
        self.device = get_device()
        set_seed(config["seed"])

    def load_artifacts(self):
        pre_dir = self.config["preprocessed_dir"]
        map_dir = self.config["mappings_dir"]

        train_pos = pd.read_csv(os.path.join(pre_dir, "train_pos.csv"))
        train_ui = load_pickle(os.path.join(pre_dir, "train_user_items.pkl"))
        test_ui = load_pickle(os.path.join(pre_dir, "test_user_items.pkl"))
        stats = load_json(os.path.join(map_dir, "stats.json"))
        return train_pos, train_ui, test_ui, stats

    def build_edge_index(self, train_pos, num_users):
        users = torch.tensor(train_pos["user_idx"].values, dtype=torch.long)
        items = torch.tensor(train_pos["movie_idx"].values + num_users, dtype=torch.long)
        edge_index = torch.stack([
            torch.cat([users, items]),
            torch.cat([items, users])
        ], dim=0).to(self.device)
        return edge_index

    def plot_history(self, losses, recalls, precisions, ndcgs, top_k, plots_dir):
        os.makedirs(plots_dir, exist_ok=True)
        fig, axes = plt.subplots(1, 4, figsize=(24, 5))

        axes[0].plot(range(1, len(losses) + 1), losses, color="blue")
        axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("BPR Loss")
        axes[0].set_title("Training Loss"); axes[0].grid(True)

        er, r = zip(*recalls)
        axes[1].plot(er, r, "o-", color="green")
        axes[1].set_xlabel("Epoch"); axes[1].set_ylabel(f"Recall@{top_k}")
        axes[1].set_title(f"Recall@{top_k}"); axes[1].grid(True)

        ep, p = zip(*precisions)
        axes[2].plot(ep, p, "o-", color="orange")
        axes[2].set_xlabel("Epoch"); axes[2].set_ylabel(f"Precision@{top_k}")
        axes[2].set_title(f"Precision@{top_k}"); axes[2].grid(True)

        en, n = zip(*ndcgs)
        axes[3].plot(en, n, "o-", color="red")
        axes[3].set_xlabel("Epoch"); axes[3].set_ylabel(f"NDCG@{top_k}")
        axes[3].set_title(f"NDCG@{top_k}"); axes[3].grid(True)

        plt.tight_layout()
        out_path = os.path.join(plots_dir, "training_curves.png")
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"Saved plot to {out_path}")

    def run(self):
        print("=" * 60)
        print("TRAINING")
        print("=" * 60)

        train_pos, train_ui, test_ui, stats = self.load_artifacts()
        num_users = stats["num_users"]
        num_items = stats["num_movies"]

        edge_index = self.build_edge_index(train_pos, num_users)

        model = LightGCN(
            num_users=num_users,
            num_items=num_items,
            embedding_dim=self.config["embedding_dim"],
            num_layers=self.config["num_layers"],
        ).to(self.device)

        optimizer = torch.optim.Adam(model.parameters(), lr=self.config["learning_rate"])

        dataset = BPRDataset(train_pos, train_ui, num_items)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=self.config["batch_size"], shuffle=True, num_workers=0
        )

        os.makedirs(self.config["models_dir"], exist_ok=True)
        os.makedirs(self.config["metrics_dir"], exist_ok=True)
        model_path = os.path.join(self.config["models_dir"], self.config["model_name"])

        losses, recalls, precisions, ndcgs = [], [], [], []
        best_recall, best_epoch, patience_count = 0.0, 0, 0
        top_k = self.config["top_k"]

        for epoch in range(1, self.config["num_epochs"] + 1):
            model.train()
            total, n = 0.0, 0
            for u, p, ne in loader:
                u = u.to(self.device); p = p.to(self.device); ne = ne.to(self.device)
                u_e, p_e, n_e, u0, p0, n0 = model(edge_index, u, p, ne)
                loss = bpr_loss(u_e, p_e, n_e, u0, p0, n0, self.config["reg_weight"])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item()
                n += 1
            avg_loss = total / n
            losses.append(avg_loss)

            if epoch % self.config["eval_every"] == 0 or epoch == 1:
                rec, prec, ndcg = compute_metrics(
                    model, edge_index, train_ui, test_ui,
                    num_users, num_items, K=top_k, device=self.device
                )
                recalls.append((epoch, rec))
                precisions.append((epoch, prec))
                ndcgs.append((epoch, ndcg))

                marker = ""
                if rec > best_recall:
                    best_recall = rec
                    best_epoch = epoch
                    patience_count = 0
                    torch.save(model.state_dict(), model_path)
                    marker = " *"
                else:
                    patience_count += self.config["eval_every"]

                print(f"Epoch {epoch:3d} | Loss {avg_loss:.4f} | "
                      f"Recall@{top_k} {rec:.4f} | NDCG@{top_k} {ndcg:.4f}{marker}")

                if patience_count >= self.config["patience"]:
                    print(f"Early stopping at epoch {epoch}")
                    break

        self.plot_history(losses, recalls, precisions, ndcgs, top_k, self.config["plots_dir"])

        model.load_state_dict(torch.load(model_path))
        final_metrics = {}
        for k in [5, 10, 20, 50]:
            r, p, nd = compute_metrics(
                model, edge_index, train_ui, test_ui,
                num_users, num_items, K=k, device=self.device
            )
            final_metrics[f"Recall@{k}"] = r
            final_metrics[f"Precision@{k}"] = p
            final_metrics[f"NDCG@{k}"] = nd
        final_metrics["best_epoch"] = best_epoch
        final_metrics["best_recall@10"] = best_recall

        save_json(final_metrics, os.path.join(self.config["metrics_dir"], "metrics.json"))
        print(f"Final metrics: {final_metrics}")
