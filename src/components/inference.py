
import os
import shutil
import torch
import pandas as pd
from src.utils.common import read_params, load_pickle, load_json, save_json, get_device
from src.components.model import LightGCN


class RecommenderService:
    def __init__(self, params_path="params.yaml"):
        params = read_params(params_path)
        self.config = params["inference"]
        self.training_config = params["training"]
        self.testing_config = params["testing"]
        self.device = get_device()
        self.model = None
        self.artifacts = None
        self.edge_index = None

    def _production_ready(self):
        prod = self.config["production_dir"]
        required = [
            self.config["model_name"],
            "stats.json",
            "user_to_idx.pkl",
            "movie_to_idx.pkl",
            "idx_to_user.pkl",
            "idx_to_movie.pkl",
            "movie_id_to_title.pkl",
            "train_user_items.pkl",
            "test_user_items.pkl",
            "train_pos.csv",
        ]
        return all(os.path.exists(os.path.join(prod, f)) for f in required)

    def validate_metrics(self):
        thresholds = self.config["promotion_thresholds"]
        report = {"passed": True, "checks": [], "reasons": []}

        metrics_path = os.path.join(
            self.training_config["metrics_dir"], "metrics.json"
        )
        test_summary_path = os.path.join(
            self.config["test_results_dir"], "test_summary.json"
        )

        if not os.path.exists(metrics_path):
            report["passed"] = False
            report["reasons"].append(f"Missing training metrics at {metrics_path}")
            return report

        if not os.path.exists(test_summary_path):
            report["passed"] = False
            report["reasons"].append(f"Missing test summary at {test_summary_path}")
            return report

        train_metrics = load_json(metrics_path)
        test_summary = load_json(test_summary_path)

        checks_config = [
            ("Recall@10",
             train_metrics.get("Recall@10", 0),
             thresholds["min_recall_at_10"]),
            ("NDCG@10",
             train_metrics.get("NDCG@10", 0),
             thresholds["min_ndcg_at_10"]),
            ("Hit Rate @10",
             test_summary.get("overall_hit_rate", 0),
             thresholds["min_hit_rate_at_10"]),
            ("% Users with Hit",
             test_summary.get("percent_users_with_hit", 0),
             thresholds["min_percent_users_with_hit"]),
        ]

        for name, actual, required in checks_config:
            passed = actual >= required
            report["checks"].append({
                "metric": name,
                "actual": round(float(actual), 4),
                "required": required,
                "passed": passed,
            })
            if not passed:
                report["passed"] = False
                report["reasons"].append(
                    f"{name}: {actual:.4f} < required {required}"
                )

        return report

    def print_validation_report(self, report):
        print("=" * 60)
        print("MODEL VALIDATION REPORT")
        print("=" * 60)
        for check in report["checks"]:
            status = "PASS" if check["passed"] else "FAIL"
            print(f"  [{status}] {check['metric']:20s} "
                  f"actual={check['actual']:.4f}  required>={check['required']}")

        print("-" * 60)
        if report["passed"]:
            print("DECISION: All checks passed. Model APPROVED for production.")
        else:
            print("DECISION: Model REJECTED. Reasons:")
            for r in report["reasons"]:
                print(f"  - {r}")
        print("=" * 60)

    def push_to_production(self):
        prod = self.config["production_dir"]
        os.makedirs(prod, exist_ok=True)

        src_model = os.path.join(self.config["models_dir"], self.config["model_name"])
        shutil.copy(src_model, os.path.join(prod, self.config["model_name"]))

        map_dir = self.config["mappings_dir"]
        for f in ["user_to_idx.pkl", "movie_to_idx.pkl", "idx_to_user.pkl",
                  "idx_to_movie.pkl", "movie_id_to_title.pkl", "stats.json"]:
            shutil.copy(os.path.join(map_dir, f), os.path.join(prod, f))

        pre_dir = self.config["preprocessed_dir"]
        for f in ["train_pos.csv", "train_user_items.pkl", "test_user_items.pkl"]:
            shutil.copy(os.path.join(pre_dir, f), os.path.join(prod, f))

        print(f"Model and artifacts pushed to {prod}")

    def promote(self):
        print("Running promotion pipeline...")
        report = self.validate_metrics()
        self.print_validation_report(report)

        report_path = os.path.join(
            self.config["production_dir"], "validation_report.json"
        )

        if report["passed"] or self.config.get("force_push", False):
            if not report["passed"] and self.config.get("force_push", False):
                print("WARNING: Force push enabled. Promoting despite failed checks.")
            self.push_to_production()
            os.makedirs(self.config["production_dir"], exist_ok=True)
            save_json(report, report_path)
            print(f"Validation report saved to {report_path}")
            return True
        else:
            print("Model NOT promoted. Keeping existing production version.")
            os.makedirs("artifacts/validation", exist_ok=True)
            save_json(report, "artifacts/validation/last_rejected_report.json")
            return False

    def load(self):
        if not self._production_ready():
            raise RuntimeError(
                "Production folder is empty or incomplete. "
                "Run the inference pipeline (promotion) first: "
                "`python -m src.pipelines.inference_pipeline`"
            )

        prod = self.config["production_dir"]
        stats = load_json(os.path.join(prod, "stats.json"))
        num_users = stats["num_users"]
        num_items = stats["num_movies"]

        self.model = LightGCN(
            num_users=num_users,
            num_items=num_items,
            embedding_dim=self.training_config["embedding_dim"],
            num_layers=self.training_config["num_layers"],
        ).to(self.device)
        self.model.load_state_dict(
            torch.load(os.path.join(prod, self.config["model_name"]),
                       map_location=self.device)
        )
        self.model.eval()

        self.artifacts = {
            "user_to_idx": load_pickle(os.path.join(prod, "user_to_idx.pkl")),
            "movie_to_idx": load_pickle(os.path.join(prod, "movie_to_idx.pkl")),
            "idx_to_user": load_pickle(os.path.join(prod, "idx_to_user.pkl")),
            "idx_to_movie": load_pickle(os.path.join(prod, "idx_to_movie.pkl")),
            "movie_id_to_title": load_pickle(os.path.join(prod, "movie_id_to_title.pkl")),
            "train_user_items": load_pickle(os.path.join(prod, "train_user_items.pkl")),
            "num_users": num_users,
            "num_items": num_items,
        }

        train_pos = pd.read_csv(os.path.join(prod, "train_pos.csv"))
        users = torch.tensor(train_pos["user_idx"].values, dtype=torch.long)
        items = torch.tensor(train_pos["movie_idx"].values + num_users, dtype=torch.long)
        self.edge_index = torch.stack([
            torch.cat([users, items]),
            torch.cat([items, users])
        ], dim=0).to(self.device)

        print(f"Model loaded from {prod} on device {self.device}")

    def recommend(self, user_id, top_k=10, exclude_seen=True):
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        if user_id not in self.artifacts["user_to_idx"]:
            return {"user_id": user_id, "error": "User not found", "recommendations": []}

        user_idx = self.artifacts["user_to_idx"][user_id]
        user_tensor = torch.tensor([user_idx], dtype=torch.long).to(self.device)

        with torch.no_grad():
            scores = self.model.predict(self.edge_index, user_tensor).squeeze()

        if exclude_seen:
            train_items = list(self.artifacts["train_user_items"].get(user_idx, set()))
            if train_items:
                scores[train_items] = -float("inf")

        top_scores, top_idx = torch.topk(scores, top_k)

        recommendations = []
        for rank, (movie_idx, score) in enumerate(
            zip(top_idx.cpu().numpy(), top_scores.cpu().numpy()), 1
        ):
            mid = self.artifacts["idx_to_movie"][int(movie_idx)]
            title = self.artifacts["movie_id_to_title"].get(mid, "Unknown")
            recommendations.append({
                "rank": rank,
                "movie_id": int(mid),
                "title": title,
                "score": float(score),
            })

        return {
            "user_id": user_id,
            "top_k": top_k,
            "recommendations": recommendations,
        }

    def recommend_batch(self, user_ids, top_k=10, exclude_seen=True):
        return [self.recommend(uid, top_k, exclude_seen) for uid in user_ids]
