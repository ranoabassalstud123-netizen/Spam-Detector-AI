import pickle
import gradio as gr

model=pickle.load(open("model.pkl","rb"))
vectorizer=pickle.load(open("vectorizer.pkl","rb"))

def predict(message):
    data=vectorizer.transform([message])
    result=model.predict(data)[0]
    return "Spam ❌" if result == 1 else "Not Spam ✅"


interface=gr.Interface(
    fn=predict,
    inputs="text",
    outputs="text",
    title="Spam Detector AI"
    
)

interface.launch()