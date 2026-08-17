
import sys
from src.components.inference import RecommenderService


def main():
    service = RecommenderService(params_path="params.yaml")
    promoted = service.promote()

    if not promoted:
        print("\nInference pipeline finished. Model NOT promoted.")
        sys.exit(0)






if __name__ == "__main__":
    main()
