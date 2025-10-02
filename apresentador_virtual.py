import tkinter as tk
from tkinter import filedialog
import cv2
import mediapipe as mp
import joblib
import numpy as np
import fitz  # PyMuPDF
from PIL import Image, ImageTk
import time

# --- LÓGICA DE GESTOS (A mesma de antes) ---
MODEL_PATH = 'gesture_model.pkl'
ACTION_MAP = {
    0: {'name': 'fechado (Proximo)', 'action': 'next'},
    2: {'name': 'abeto (Anterior)', 'action': 'prev'} # Alterado para voltar a página
}

class GesturePresenterApp:
    def __init__(self, window):
        self.window = window
        self.window.title("Apresentador Virtual com Gestos")
        self.window.geometry("1200x700")

        # --- Variáveis de estado ---
        self.pdf_document = None
        self.current_page = 0
        self.total_pages = 0
        self.last_action_time = 0
        self.debounce_time = 1.5 # Aumentar o tempo para evitar pulos de página

        # --- Carregar modelo de ML ---
        self.model = joblib.load(MODEL_PATH)
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)

        # --- Configurar a Interface Gráfica ---
        self.setup_gui()

        # --- Iniciar a câmera ---
        self.cap = cv2.VideoCapture(0)
        self.update_frame()

    def setup_gui(self):
        # Frame principal que divide a janela em duas colunas
        main_frame = tk.Frame(self.window)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Frame do PDF (à esquerda)
        self.pdf_frame = tk.Frame(main_frame, bg="gray")
        self.pdf_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.pdf_label = tk.Label(self.pdf_frame, text="Abra um arquivo PDF para começar", font=("Helvetica", 16))
        self.pdf_label.pack(expand=True)

        # Frame da Câmera e Controles (à direita)
        self.camera_frame = tk.Frame(main_frame, width=400)
        self.camera_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=10, pady=10)
        self.camera_frame.pack_propagate(False) # Impede que o frame mude de tamanho

        # Widget para exibir a câmera
        self.camera_label = tk.Label(self.camera_frame)
        self.camera_label.pack()

        # Botão para abrir arquivo
        open_button = tk.Button(self.camera_frame, text="Abrir Arquivo (PDF)", command=self.open_file)
        open_button.pack(pady=10)

        # Label para mostrar o gesto detectado
        self.gesture_status_label = tk.Label(self.camera_frame, text="Gesto: Nenhum", font=("Helvetica", 14))
        self.gesture_status_label.pack(pady=10)
        
        # Label para paginação
        self.page_info_label = tk.Label(self.camera_frame, text="Página: -/-", font=("Helvetica", 14))
        self.page_info_label.pack(pady=10)


    def open_file(self):
        filepath = filedialog.askopenfilename(
            filetypes=[("PDF Files", "*.pdf"), ("All files", "*.*")]
        )
        if not filepath:
            return
        
        # Carrega o documento PDF
        self.pdf_document = fitz.open(filepath)
        self.total_pages = len(self.pdf_document)
        self.current_page = 0
        self.show_page()

    def show_page(self):
        if not self.pdf_document:
            return
            
        # Carrega a página atual do PDF
        page = self.pdf_document.load_page(self.current_page)
        
        # Renderiza a página como uma imagem
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2)) # Aumenta a resolução
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        
        # Redimensiona a imagem para caber no frame, mantendo a proporção
        img.thumbnail((self.pdf_frame.winfo_width(), self.pdf_frame.winfo_height()))

        img_tk = ImageTk.PhotoImage(img)
        self.pdf_label.config(image=img_tk, text="")
        self.pdf_label.image = img_tk # Guarda a referência para não ser coletado pelo garbage collector
        
        self.page_info_label.config(text=f"Página: {self.current_page + 1}/{self.total_pages}")

    def next_page(self):
        if self.pdf_document and self.current_page < self.total_pages - 1:
            self.current_page += 1
            self.show_page()

    def prev_page(self):
        if self.pdf_document and self.current_page > 0:
            self.current_page -= 1
            self.show_page()

    def update_frame(self):
        success, frame = self.cap.read()
        if not success:
            self.window.after(10, self.update_frame)
            return

        frame = cv2.flip(frame, 1) # Efeito espelho
        
        # Lógica de detecção de gestos
        self.detect_gesture(frame)

        # Converte a imagem do OpenCV (BGR) para o formato do Pillow (RGB)
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        
        # Redimensiona para o frame da câmera
        img.thumbnail((380, 280))

        img_tk = ImageTk.PhotoImage(image=img)
        
        # Atualiza o label da câmera
        self.camera_label.config(image=img_tk)
        self.camera_label.image = img_tk

        # Chama a função de update novamente após 15ms
        self.window.after(15, self.update_frame)
    
    def detect_gesture(self, frame):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)

        current_gesture = "Nenhum"
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            mp.solutions.drawing_utils.draw_landmarks(
                frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

            # Normaliza os dados e faz a predição
            wrist = hand_landmarks.landmark[0]
            landmarks_relative = []
            for lm in hand_landmarks.landmark:
                landmarks_relative.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])
            
            prediction = self.model.predict([landmarks_relative])
            predicted_label = int(prediction[0])
            gesture_info = ACTION_MAP.get(predicted_label)

            if gesture_info:
                current_gesture = gesture_info['name']
                
                # Executa a ação com debounce
                current_time = time.time()
                if current_time - self.last_action_time > self.debounce_time:
                    action = gesture_info['action']
                    if action == 'next':
                        self.next_page()
                    elif action == 'prev':
                        self.prev_page()
                    # A ação 'pause' pode ser implementada para pausar um vídeo, etc.
                    
                    self.last_action_time = current_time
        
        self.gesture_status_label.config(text=f"Gesto: {current_gesture}")


    def on_closing(self):
        # Libera os recursos ao fechar a janela
        self.cap.release()
        self.window.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = GesturePresenterApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()