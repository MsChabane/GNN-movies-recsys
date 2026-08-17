
import os
import pandas as pd
from collections import defaultdict
from src.utils.common import save_pickle, save_json


class DataPreprocessing:
    def __init__(self, config):
        self.raw_dir = config["raw_data_dir"]
        self.preprocessed_dir = config["preprocessed_dir"]
        self.mappings_dir = config["mappings_dir"]
        self.train_file = config["train_file"]
        self.test_file = config["test_file"]
        self.items_file = config["items_file"]
        self.rating_threshold = config["rating_threshold"]

    def load_raw(self):
        train = pd.read_csv(
            os.path.join(self.raw_dir, self.train_file),
            sep="\t",
            names=["user_id", "movie_id", "rating", "timestamp"],
        )
        test = pd.read_csv(
            os.path.join(self.raw_dir, self.test_file),
            sep="\t",
            names=["user_id", "movie_id", "rating", "timestamp"],
        )
        movies = pd.read_csv(
            os.path.join(self.raw_dir, self.items_file),
            sep="|",
            encoding="latin-1",
            names=["movie_id", "title", "release_date"],
            usecols=[0, 1, 2],
        )
        print(f"Train: {train.shape}, Test: {test.shape}, Movies: {movies.shape}")
        return train, test, movies

    def build_mappings(self, train, test):
        all_users = sorted(set(train["user_id"]) | set(test["user_id"]))
        all_movies = sorted(set(train["movie_id"]) | set(test["movie_id"]))
        user_to_idx = {u: i for i, u in enumerate(all_users)}
        movie_to_idx = {m: i for i, m in enumerate(all_movies)}
        idx_to_user = {i: u for u, i in user_to_idx.items()}
        idx_to_movie = {i: m for m, i in movie_to_idx.items()}
        print(f"Users: {len(user_to_idx)}, Movies: {len(movie_to_idx)}")
        return user_to_idx, movie_to_idx, idx_to_user, idx_to_movie

    def apply_mappings(self, df, user_to_idx, movie_to_idx):
        df = df.copy()
        df["user_idx"] = df["user_id"].map(user_to_idx)
        df["movie_idx"] = df["movie_id"].map(movie_to_idx)
        return df

    def build_interaction_dicts(self, train_df, test_df):
        train_pos = train_df[train_df["rating"] >= self.rating_threshold]
        test_pos = test_df[test_df["rating"] >= self.rating_threshold]

        train_ui = defaultdict(set)
        for _, row in train_pos.iterrows():
            train_ui[int(row["user_idx"])].add(int(row["movie_idx"]))

        test_ui = defaultdict(set)
        for _, row in test_pos.iterrows():
            test_ui[int(row["user_idx"])].add(int(row["movie_idx"]))

        return train_pos, test_pos, dict(train_ui), dict(test_ui)

    def save_outputs(self, train_pos, test_pos, train_ui, test_ui,
                     user_to_idx, movie_to_idx, idx_to_user, idx_to_movie, movies):
        os.makedirs(self.preprocessed_dir, exist_ok=True)
        os.makedirs(self.mappings_dir, exist_ok=True)

        train_pos.to_csv(os.path.join(self.preprocessed_dir, "train_pos.csv"), index=False)
        test_pos.to_csv(os.path.join(self.preprocessed_dir, "test_pos.csv"), index=False)

        save_pickle(train_ui, os.path.join(self.preprocessed_dir, "train_user_items.pkl"))
        save_pickle(test_ui, os.path.join(self.preprocessed_dir, "test_user_items.pkl"))

        save_pickle(user_to_idx, os.path.join(self.mappings_dir, "user_to_idx.pkl"))
        save_pickle(movie_to_idx, os.path.join(self.mappings_dir, "movie_to_idx.pkl"))
        save_pickle(idx_to_user, os.path.join(self.mappings_dir, "idx_to_user.pkl"))
        save_pickle(idx_to_movie, os.path.join(self.mappings_dir, "idx_to_movie.pkl"))

        movie_id_to_title = dict(zip(movies["movie_id"], movies["title"]))
        save_pickle(movie_id_to_title, os.path.join(self.mappings_dir, "movie_id_to_title.pkl"))

        stats = {
            "num_users": len(user_to_idx),
            "num_movies": len(movie_to_idx),
            "num_train_interactions": int(len(train_pos)),
            "num_test_interactions": int(len(test_pos)),
        }
        save_json(stats, os.path.join(self.mappings_dir, "stats.json"))
        print(f"Stats: {stats}")

    def run(self):
        print("=" * 60)
        print("PREPROCESSING")
        print("=" * 60)
        train, test, movies = self.load_raw()
        u2i, m2i, i2u, i2m = self.build_mappings(train, test)
        train = self.apply_mappings(train, u2i, m2i)
        test = self.apply_mappings(test, u2i, m2i)
        train_pos, test_pos, train_ui, test_ui = self.build_interaction_dicts(train, test)
        self.save_outputs(train_pos, test_pos, train_ui, test_ui,
                          u2i, m2i, i2u, i2m, movies)
