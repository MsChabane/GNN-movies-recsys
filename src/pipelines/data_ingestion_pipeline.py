
from src.utils.common import read_params
from src.components.data_ingestion import DataIngestion


def main():
    params = read_params("params.yaml")
    config = params["data_ingestion"]
    pipeline = DataIngestion(config)
    pipeline.run()


if __name__ == "__main__":
    main()
