
from src.utils.common import read_params
from src.components.trainer import Trainer


def main():
    params = read_params("params.yaml")
    config = params["training"]
    pipeline = Trainer(config)
    pipeline.run()


if __name__ == "__main__":
    main()
