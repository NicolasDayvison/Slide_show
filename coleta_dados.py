import cv2
import mediapipe as mp
import numpy as np
import csv
import os

# Nomes dos gestos e suas respectivas labels numéricas
GESTURE_MAP = {
    'fechado': 0,       
    'aberto': 1    
}

# Pergunta qual gesto será coletado
current_gesture = input("Digite o nome do gesto para coletar ( fechado, aberto): ")
if current_gesture not in GESTURE_MAP:
    print("Gesto inválido!")
    exit()

LABEL = GESTURE_MAP[current_gesture]
NUM_SAMPLES = 50  # Quantas amostras coletar por gesto
DATA_PATH = 'gestures.csv'

# Inicializa MediaPipe e OpenCV
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
cap = cv2.VideoCapture(0)

# Cria o arquivo CSV se não existir e escreve o cabeçalho
if not os.path.exists(DATA_PATH):
    # Cabeçalho: 'label' e depois x0, y0, z0, x1, y1, z1 ... para os 21 landmarks
    header = ['label'] + [f'{axis}{i}' for i in range(21) for axis in ['x', 'y', 'z']]
    with open(DATA_PATH, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)

print(f"Coletando dados para o gesto: '{current_gesture}'. Posicione a mão e pressione 's' para salvar.")
print("Pressione 'q' para sair.")

sample_count = 0
while cap.isOpened() and sample_count < NUM_SAMPLES:
    success, image = cap.read()
    if not success:
        continue

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        
        mp.solutions.drawing_utils.draw_landmarks(
            image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Lógica de coleta ao pressionar 's'
        if cv2.waitKey(5) & 0xFF == ord('s'):
            wrist = hand_landmarks.landmark[0]
            landmarks_relative = []
            for lm in hand_landmarks.landmark:
                landmarks_relative.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])
            
            with open(DATA_PATH, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([LABEL] + landmarks_relative)
            
            sample_count += 1
            print(f"Amostra {sample_count}/{NUM_SAMPLES} salva para '{current_gesture}'")

    cv2.imshow('Coleta de Dados', image)

    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

print("Coleta finalizada!")
cap.release()
cv2.destroyAllWindows()