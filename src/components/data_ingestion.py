
import os
import urllib.request
import zipfile


class DataIngestion:
    def __init__(self, config):
        self.dataset_url = config["dataset_url"]
        self.raw_data_dir = config["raw_data_dir"]
        self.extracted_folder = config["extracted_folder"]

    def download_dataset(self):
        os.makedirs(self.raw_data_dir, exist_ok=True)
        zip_path = os.path.join(self.raw_data_dir, "dataset.zip")

        if not os.path.exists(zip_path):
            print(f"Downloading from {self.dataset_url}")
            urllib.request.urlretrieve(self.dataset_url, zip_path)
            print(f"Saved to {zip_path}")
        else:
            print(f"Zip already exists at {zip_path}")
        return zip_path

    def extract_dataset(self, zip_path):
        extract_path = os.path.join(self.raw_data_dir, self.extracted_folder)
        if not os.path.exists(extract_path) or not os.listdir(extract_path):
            print(f"Extracting to {self.raw_data_dir}")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(self.raw_data_dir)
        else:
            print(f"Already extracted at {extract_path}")
        return extract_path

    def run(self):
        print("=" * 60)
        print("DATA INGESTION")
        print("=" * 60)
        zip_path = self.download_dataset()
        extract_path = self.extract_dataset(zip_path)
        print(f"Files: {os.listdir(extract_path)}")
        return extract_path
