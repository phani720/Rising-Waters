import json
from pathlib import Path

nb_path = Path('flood_prediction_.ipynb')

cells = []

cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": ["# Flood Prediction Notebook\n", "This notebook trains a simple flood-prediction model from the local dataset in the workspace.\n"]
})

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "from pathlib import Path\n",
        "import pandas as pd\n",
        "from sklearn.ensemble import RandomForestClassifier\n",
        "from sklearn.metrics import accuracy_score, classification_report, confusion_matrix\n",
        "from sklearn.model_selection import train_test_split\n",
        "from sklearn.neighbors import KNeighborsClassifier\n",
        "from sklearn.preprocessing import StandardScaler\n",
        "from sklearn.tree import DecisionTreeClassifier\n",
        "import pickle\n",
        "\n",
        "def load_dataset():\n",
        "    candidates = [\n",
        "        Path('data sets/flood'),\n",
        "        Path('data sets/flood.csv'),\n",
        "        Path('data sets/flood.tsv'),\n",
        "        Path('data sets/flood.txt'),\n",
        "    ]\n",
        "    for path in candidates:\n",
        "        if path.exists() and path.is_file():\n",
        "            if path.suffix.lower() in {'.csv', '.txt', '.tsv'}:\n",
        "                sep = '\\t' if path.suffix.lower() in {'.tsv', '.txt'} else ','\n",
        "                return pd.read_csv(path, sep=sep)\n",
        "            if path.suffix.lower() in {'.xlsx', '.xls'}:\n",
        "                return pd.read_excel(path)\n",
        "            if path.suffix.lower() == '':\n",
        "                return pd.read_csv(path, sep='\\t')\n",
        "    raise FileNotFoundError('Could not find a flood dataset file in the workspace.')\n",
        "\n",
        "dataset = load_dataset()\n",
        "print('Loaded dataset shape:', dataset.shape)\n",
        "print(dataset.head())\n",
        "print('Columns:', dataset.columns.tolist())\n",
    ]
})

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "feature_columns = [col for col in dataset.columns if col != 'flood']\n",
        "X = dataset[feature_columns].values\n",
        "y = dataset['flood'].values\n",
        "\n",
        "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=10)\n",
        "\n",
        "scaler = StandardScaler()\n",
        "X_train = scaler.fit_transform(X_train)\n",
        "X_test = scaler.transform(X_test)\n",
    ]
})

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "models = {\n",
        "    'Decision Tree': DecisionTreeClassifier(random_state=42),\n",
        "    'Random Forest': RandomForestClassifier(random_state=42),\n",
        "    'KNN': KNeighborsClassifier(n_neighbors=5),\n",
        "}\n",
        "\n",
        "for name, model in models.items():\n",
        "    model.fit(X_train, y_train)\n",
        "    y_pred = model.predict(X_test)\n",
        "    print(f'\\n=== {name} ===')\n",
        "    print(f'Accuracy: {accuracy_score(y_test, y_pred):.4f}')\n",
        "    print('Confusion Matrix:')\n",
        "    print(confusion_matrix(y_test, y_pred))\n",
        "    print('Classification Report:')\n",
        "    print(classification_report(y_test, y_pred))\n",
    ]
})

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "rf_model = models['Random Forest']\n",
        "with open('rdf.pkl', 'wb') as handle:\n",
        "    pickle.dump(rf_model, handle)\n",
        "print('\\nSaved model to rdf.pkl')\n",
    ]
})

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.11"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

nb_path.write_text(json.dumps(nb, indent=1), encoding='utf-8')
print(f'Updated {nb_path}')
