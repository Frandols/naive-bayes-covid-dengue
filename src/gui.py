import tkinter as tk
from tkinter import messagebox
import joblib
import pandas as pd
from pathlib import Path

from .preprocess import SYMPTOMS_BINARY
from .utils import MODEL_PATH, guardar_caso, actualizar_modelo

# Traducciones y preguntas en español
SYMPTOMS_TRANSLATIONS = {
    'Dry Cough': 'Tos seca',
    'sour throat': 'Dolor de garganta',
    'weakness': 'Debilidad',
    'breathing problem': 'Problemas respiratorios',
    'drowsiness': 'Somnolencia',
    'pain in chest': 'Dolor en el pecho',
    'change in appetide': 'Cambio en el apetito',
    'Loss of sense of smell': 'Pérdida del sentido del olfato',
    'Headache': 'Dolor de cabeza',
    'JointPain': 'Dolor articular',
    'Bleeding': 'Sangrado',
    'fiebre': 'Fiebre (>37.5°C)'
}

QUESTIONS = {
    'Dry Cough': '¿Tiene tos seca?',
    'sour throat': '¿Tiene dolor de garganta?',
    'weakness': '¿Siente debilidad?',
    'breathing problem': '¿Tiene problemas respiratorios?',
    'drowsiness': '¿Siente somnolencia?',
    'pain in chest': '¿Tiene dolor en el pecho?',
    'change in appetide': '¿Ha cambiado su apetito?',
    'Loss of sense of smell': '¿Ha perdido el sentido del olfato?',
    'Headache': '¿Tiene dolor de cabeza?',
    'JointPain': '¿Tiene dolor articular?',
    'Bleeding': '¿Tiene sangrado?',
    'fiebre': '¿Tiene fiebre (>37.5°C)?'
}

class DiagnosticoGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Agente de Diagnóstico COVID-19 vs Dengue")
        self.model = None
        self.sintomas_vars = {}
        self.result_label = None
        self.confirm_frame = None
        self.diagnostico_var = tk.StringVar(value="COVID-19")

        self.load_model()
        self.create_widgets()

    def load_model(self):
        if not MODEL_PATH.exists():
            messagebox.showerror("Error", f"Modelo no encontrado. Ejecute primero src/model.py para entrenar y generar {MODEL_PATH}")
            self.root.quit()
        self.model = joblib.load(MODEL_PATH)

    def create_widgets(self):
        # Frame para síntomas
        symptoms_frame = tk.Frame(self.root)
        symptoms_frame.pack(pady=10)

        tk.Label(symptoms_frame, text="Ingrese sus síntomas (marque si los tiene):", font=("Arial", 12)).grid(row=0, column=0, columnspan=2, pady=5)

        row = 1
        for symptom in SYMPTOMS_BINARY + ['fiebre']:
            var = tk.IntVar()
            self.sintomas_vars[symptom] = var
            tk.Checkbutton(symptoms_frame, text=QUESTIONS[symptom], variable=var).grid(row=row, column=0, sticky="w", padx=10)
            row += 1

        # Botón diagnosticar
        tk.Button(self.root, text="Diagnosticar", command=self.diagnosticar).pack(pady=10)

        # Label para resultado
        self.result_label = tk.Label(self.root, text="", font=("Arial", 12), fg="blue")
        self.result_label.pack(pady=10)

    def diagnosticar(self):
        sintomas = pd.Series(index=SYMPTOMS_BINARY + ['fiebre'], dtype=int)
        for symptom, var in self.sintomas_vars.items():
            sintomas[symptom] = var.get()

        sintomas_df = sintomas.to_frame().T
        probabilidades = self.model.predict_proba(sintomas_df)[0]
        clases = self.model.classes_

        resultados = {clase: prob for clase, prob in zip(clases, probabilidades)}
        diagnostico = max(resultados, key=resultados.get)

        result_text = f"Diagnóstico: {diagnostico}\nProbabilidades:\n"
        for clase, prob in resultados.items():
            result_text += f"{clase}: {prob:.2f}\n"

        self.result_label.config(text=result_text)

        # Crear frame para confirmar
        if self.confirm_frame:
            self.confirm_frame.destroy()
        self.confirm_frame = tk.Frame(self.root)
        self.confirm_frame.pack(pady=10)

        tk.Label(self.confirm_frame, text="¿Cuál es el diagnóstico real?", font=("Arial", 10)).pack()

        for option in ["COVID-19", "Dengue", "Otro"]:
            tk.Radiobutton(self.confirm_frame, text=option, variable=self.diagnostico_var, value=option).pack(anchor="w")

        tk.Button(self.confirm_frame, text="Confirmar y Guardar", command=self.confirmar).pack(pady=5)

    def confirmar(self):
        diagnostico_real = self.diagnostico_var.get()
        sintomas_dict = {symptom: var.get() for symptom, var in self.sintomas_vars.items()}
        guardar_caso(sintomas_dict, diagnostico_real)
        actualizar_modelo(nuevo_caso={**sintomas_dict, 'diagnóstico': diagnostico_real})
        messagebox.showinfo("Guardado", f"Caso guardado y modelo actualizado con el diagnóstico real: {diagnostico_real}")

def main():
    root = tk.Tk()
    app = DiagnosticoGUI(root)
    root.mainloop()

if __name__ == '__main__':
    main()