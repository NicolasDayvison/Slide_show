import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib # Para salvar o modelo

# Carregar os dados
# Certifique-se que o arquivo 'gestures.csv' já foi criado pelo script anterior
try:
    data = pd.read_csv('gestures.csv')
except FileNotFoundError:
    print("Erro: Arquivo 'gestures.csv' não encontrado.")
    print("Por favor, execute o script 'coleta_dados.py' primeiro para gerar os dados.")
    exit()


# Separar features (coordenadas) e labels (gestos)

X = data.drop('label', axis=1) # Todas as colunas, exceto 'label'
y = data['label']              # Apenas a coluna 'label'

# Dividir os dados em conjuntos de treino e teste
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Criar e treinar o modelo
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Avaliar o modelo
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Acurácia do modelo: {accuracy * 100:.2f}%")

# Salvar o modelo treinado para uso posterior
joblib.dump(model, 'gesture_model.pkl')
print("Modelo salvo como 'gesture_model.pkl'")