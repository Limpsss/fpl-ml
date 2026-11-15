from fpl_ml.data.features import features_main
from fpl_ml.data.download import download
from fpl_ml.data.merge import merge

def main():
    download()
    merge()
    features_main()

if __name__ == "__main__":
    main()