
from src.utils.common import read_params
from src.components.data_preprocessing import DataPreprocessing


def main():
    params = read_params("params.yaml")
    config = params["preprocessing"]
    pipeline = DataPreprocessing(config)
    pipeline.run()


if __name__ == "__main__":
    main()
