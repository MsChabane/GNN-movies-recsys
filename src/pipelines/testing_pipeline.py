
from src.utils.common import read_params
from src.components.tester import Tester


def main():
    params = read_params("params.yaml")
    config = params["testing"]
    training_config = params["training"]
    pipeline = Tester(config, training_config)
    pipeline.run()


if __name__ == "__main__":
    main()
