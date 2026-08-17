
import os
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from src.utils.common import load_pickle, load_json, save_json, get_device
from src.components.model import LightGCN
from src.components.evaluator import compute_metrics


class Tester:
    def __init__(self, config, training_config):
        self.config = config
        self.training_config = training_config
        self.device = get_device()

    def load_artifacts(self):
        pre_dir = self.config["preprocessed_dir"]
        map_dir = self.config["mappings_dir"]

        train_pos = pd.read_csv(os.path.join(pre_dir, "train_pos.csv"))
        train_ui = load_pickle(os.path.join(pre_dir, "train_user_items.pkl"))
        test_ui = load_pickle(os.path.join(pre_dir, "test_user_items.pkl"))
        stats = load_json(os.path.join(map_dir, "stats.json"))
        idx_to_user = load_pickle(os.path.join(map_dir, "idx_to_user.pkl"))
        idx_to_movie = load_pickle(os.path.join(map_dir, "idx_to_movie.pkl"))
        movie_id_to_title = load_pickle(os.path.join(map_dir, "movie_id_to_title.pkl"))
        return train_pos, train_ui, test_ui, stats, idx_to_user, idx_to_movie, movie_id_to_title

    def load_model(self, num_users, num_items):
        model = LightGCN(
            num_users=num_users,
            num_items=num_items,
            embedding_dim=self.training_config["embedding_dim"],
            num_layers=self.training_config["num_layers"],
        ).to(self.device)
        model_path = os.path.join(self.config["models_dir"], self.config["model_name"])
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        model.eval()
        return model

    def build_edge_index(self, train_pos, num_users):
        users = torch.tensor(train_pos["user_idx"].values, dtype=torch.long)
        items = torch.tensor(train_pos["movie_idx"].values + num_users, dtype=torch.long)
        edge_index = torch.stack([
            torch.cat([users, items]),
            torch.cat([items, users])
        ], dim=0).to(self.device)
        return edge_index

    def compute_per_user_hits(self, model, edge_index, train_ui, test_ui, K, idx_to_user):
        per_user_records = []
        test_users = list(test_ui.keys())

        with torch.no_grad():
            for start in range(0, len(test_users), 256):
                batch = test_users[start:start + 256]
                user_tensor = torch.tensor(batch, dtype=torch.long).to(self.device)
                scores = model.predict(edge_index, user_tensor)

                for i, user_idx in enumerate(batch):
                    train_items = list(train_ui.get(user_idx, set()))
                    if train_items:
                        scores[i, train_items] = -float("inf")

                    _, topk = torch.topk(scores[i], K)
                    topk_set = set(topk.cpu().numpy().tolist())
                    true_items = test_ui[user_idx]

                    if not true_items:
                        continue

                    hits = len(topk_set & true_items)
                    hit_rate = hits / len(true_items)
                    precision = hits / K
                    is_hit = int(hits > 0)

                    per_user_records.append({
                        "user_idx": user_idx,
                        "user_id": idx_to_user[user_idx],
                        "num_test_items": len(true_items),
                        "num_hits": hits,
                        "hit_rate": hit_rate,
                        "precision_at_k": precision,
                        "at_least_one_hit": is_hit,
                    })

        return pd.DataFrame(per_user_records)

    def plot_hit_rate_distribution(self, df, K, out_path):
        plt.figure(figsize=(10, 5))
        plt.hist(df["hit_rate"].values, bins=20, edgecolor="black", color="steelblue")
        plt.xlabel(f"Hit Rate @ {K}")
        plt.ylabel("Number of Users")
        plt.title(f"Distribution of Hit Rate @ {K} per User")
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"Saved plot: {out_path}")

    def plot_hits_per_user(self, df, K, out_path):
        counts = df["num_hits"].value_counts().sort_index()
        plt.figure(figsize=(10, 5))
        plt.bar(counts.index, counts.values, edgecolor="black", color="coral")
        plt.xlabel(f"Number of Hits in Top-{K}")
        plt.ylabel("Number of Users")
        plt.title(f"Number of Hits per User (K={K})")
        plt.xticks(range(0, K + 1))
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"Saved plot: {out_path}")

    def plot_metrics_at_k(self, metrics_per_k, out_path):
        ks = sorted(metrics_per_k.keys())
        recalls = [metrics_per_k[k]["recall"] for k in ks]
        precisions = [metrics_per_k[k]["precision"] for k in ks]
        ndcgs = [metrics_per_k[k]["ndcg"] for k in ks]

        plt.figure(figsize=(10, 5))
        plt.plot(ks, recalls, "o-", label="Recall@K", color="green")
        plt.plot(ks, precisions, "o-", label="Precision@K", color="orange")
        plt.plot(ks, ndcgs, "o-", label="NDCG@K", color="red")
        plt.xlabel("K")
        plt.ylabel("Metric value")
        plt.title("Test Metrics at different K values")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"Saved plot: {out_path}")

    def run(self):
        print("=" * 60)
        print("TESTING PIPELINE")
        print("=" * 60)

        train_pos, train_ui, test_ui, stats, idx_to_user, idx_to_movie, movie_id_to_title = self.load_artifacts()
        num_users = stats["num_users"]
        num_items = stats["num_movies"]

        model = self.load_model(num_users, num_items)
        edge_index = self.build_edge_index(train_pos, num_users)

        os.makedirs(self.config["test_results_dir"], exist_ok=True)
        os.makedirs(self.config["plots_dir"], exist_ok=True)

        metrics_per_k = {}
        for K in self.config["top_k_values"]:
            recall, precision, ndcg = compute_metrics(
                model, edge_index, train_ui, test_ui,
                num_users, num_items, K=K, device=self.device
            )
            metrics_per_k[K] = {
                "recall": recall,
                "precision": precision,
                "ndcg": ndcg,
            }
            print(f"K={K:3d} | Recall {recall:.4f} | Precision {precision:.4f} | NDCG {ndcg:.4f}")

        primary_k = self.config["primary_top_k"]
        per_user_df = self.compute_per_user_hits(
            model, edge_index, train_ui, test_ui, primary_k, idx_to_user
        )

        per_user_path = os.path.join(self.config["test_results_dir"], "per_user_hits.csv")
        per_user_df.to_csv(per_user_path, index=False)
        print(f"Saved per-user hits to {per_user_path}")

        overall_summary = {
            "primary_top_k": primary_k,
            "num_test_users_evaluated": int(len(per_user_df)),
            "overall_hit_rate": float(per_user_df["hit_rate"].mean()),
            "users_with_at_least_one_hit": int(per_user_df["at_least_one_hit"].sum()),
            "percent_users_with_hit": float(per_user_df["at_least_one_hit"].mean() * 100),
            "total_hits": int(per_user_df["num_hits"].sum()),
            "total_test_positives": int(per_user_df["num_test_items"].sum()),
            "avg_hits_per_user": float(per_user_df["num_hits"].mean()),
            "median_hit_rate": float(per_user_df["hit_rate"].median()),
            "metrics_per_k": {str(k): v for k, v in metrics_per_k.items()},
        }

        summary_path = os.path.join(self.config["test_results_dir"], "test_summary.json")
        save_json(overall_summary, summary_path)
        print(f"Saved test summary to {summary_path}")

        self.plot_hit_rate_distribution(
            per_user_df, primary_k,
            os.path.join(self.config["plots_dir"], "hit_rate_distribution.png")
        )
        self.plot_hits_per_user(
            per_user_df, primary_k,
            os.path.join(self.config["plots_dir"], "hits_per_user.png")
        )
        self.plot_metrics_at_k(
            metrics_per_k,
            os.path.join(self.config["plots_dir"], "metrics_at_k.png")
        )

        print("\n" + "=" * 60)
        print("TEST SUMMARY")
        print("=" * 60)
        print(f"Users evaluated:              {overall_summary['num_test_users_evaluated']}")
        print(f"Overall Hit Rate @ {primary_k}:        {overall_summary['overall_hit_rate']:.4f}")
        print(f"Users with >=1 hit:           {overall_summary['users_with_at_least_one_hit']} "
              f"({overall_summary['percent_users_with_hit']:.2f}%)")
        print(f"Total hits / test positives:  {overall_summary['total_hits']} / {overall_summary['total_test_positives']}")
        print(f"Avg hits per user:            {overall_summary['avg_hits_per_user']:.2f}")
