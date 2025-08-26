import os
import pandas as pd
import numpy as np
from pathlib import Path
import tkinter as tk
from tkinter import ttk
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import tensorflow as tf


ARQUIVO_DADOS = 'alunos_evasao.csv'
MODELO_PATH = 'modelo_evasao.h5'

if not os.path.exists(ARQUIVO_DADOS):
    raise FileNotFoundError(f"Arquivo '{ARQUIVO_DADOS}' não encontrado")

df = pd.read_csv(ARQUIVO_DADOS)

x = df[['frequencia', 'media_final', 'trabalha']].values
y = df['evadiu'].values

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

if Path(MODELO_PATH).exists():
    model = tf.keras.models.load_model(MODELO_PATH)

else:
    model = tf.keras.models.Sequential([
        tf.keras.layers.Dense(64, activation='relu', input_shape=(3,)),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
   
    model.fit(x_train, y_train, epochs=50, batch_size=8, verbose=0)
    model.save(MODELO_PATH)

loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"Modelo Carregado. Acurácia em teste: {accuracy:.2%}")


if accuracy < 0.85:
    raise ValueError(f"Acurácia insuficiente: {accuracy:.2%}. Treine o modelo novamente com mais dados ou ajuste a rede.")

def prever():
    try:
        freq = float(entry_frequencia.get())
        media = float(entry_media.get())
        trabalha = trabalha_var.get()

        entrada = np.array([[freq, media, trabalha]])
        entrada = scaler.transform(entrada)

        pred = model.predict(entrada, verbose=0)

        if pred[0][0] > 0.5:
            resultado = "Risco de Evasão"
            label_resultado.config(text=f"Resultado: {resultado}", fg="red")
        else:
            resultado = "Provavelmente Concluirá"
            label_resultado.config(text=f"Resultado: {resultado}", fg="green")
    except Exception as e:
        label_resultado.config(text=f"Erro: {e}", fg="red")

root = tk.Tk()
root.title("Previsão de Evasão Escolar")
root.geometry("450x350")
root.configure(bg="#f0f0f0")


frame = tk.Frame(root, bg="#ffffff", padx=20, pady=20, relief=tk.RAISED, bd=2)
frame.pack(expand=True, fill="both")


tk.Label(frame, text="Frequência (%)", bg="#ffffff", font=("Arial", 12)).grid(row=0, column=0, sticky='w')
entry_frequencia = tk.Entry(frame, font=("Arial", 12))
entry_frequencia.grid(row=0, column=1, pady=5, sticky='ew')

tk.Label(frame, text="Média Final", bg="#ffffff", font=("Arial", 12)).grid(row=1, column=0, sticky='w')
entry_media = tk.Entry(frame, font=("Arial", 12))
entry_media.grid(row=1, column=1, pady=5, sticky='ew')

tk.Label(frame, text="Trabalha?", bg="#ffffff", font=("Arial", 12)).grid(row=2, column=0, sticky='w')
trabalha_var = tk.IntVar()
combo_trabalha = ttk.Combobox(frame, textvariable=trabalha_var, values=[0, 1], font=("Arial", 12), state="readonly")
combo_trabalha.grid(row=2, column=1, pady=5, sticky='ew')


btn_prever = tk.Button(frame, text="Analisar", font=("Arial", 12), command=prever, bg="#4CAF50", fg="white")
btn_prever.grid(row=3, column=0, columnspan=2, pady=10, sticky='ew')


label_resultado = tk.Label(frame, text="", bg="#ffffff", font=("Arial", 12, "bold"))
label_resultado.grid(row=4, column=0, columnspan=2, pady=10)

root.mainloop()
