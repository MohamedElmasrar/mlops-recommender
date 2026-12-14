## installation steps

make a new venv and activate it

```bash
python -m venv venv
source ./venv/bin/activate
```

install the needed packages

```bash
pip install -r requirements.txt
```

download the data

```bash
cd data/raw
wget https://files.grouplens.org/datasets/movielens/ml-1m.zip

unzip ml-1m.zip
```

Process the data
```bash
python src/data/load_data.py
```

train the model
```bash
python src/models/train.py
```

open mlflow ui
```bash
mlflow ui
```