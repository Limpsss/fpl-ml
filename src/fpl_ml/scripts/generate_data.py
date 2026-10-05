from fpl_ml.data.ingest import ingest_main
from fpl_ml.data.preprocess import preprocess_and_save_data
from fpl_ml.data.features import features_main


def main():
    ingest_main()
    preprocess_and_save_data()
    features_main()

if __name__ == "__main__":
    main()