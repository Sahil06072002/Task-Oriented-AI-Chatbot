import tkinter as tk
from transformers import T5Tokenizer, TFT5ForConditionalGeneration
import tensorflow as tf

# Initialize T5 tokenizer and model
tokenizer = T5Tokenizer.from_pretrained('t5-small')
model = TFT5ForConditionalGeneration.from_pretrained('t5-small')

# Function to generate response
def generate_response(input_text):
    input_sequence = 'translate English to English: ' + input_text
    input_ids = tokenizer(input_sequence, return_tensors='tf').input_ids
    outputs = model.generate(input_ids)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response

# Function to handle button click event
def on_click():
    user_input = entry.get()
    if user_input:
        response = generate_response(user_input)
        update_conversation(user_input, response)
        entry.delete(0, tk.END)

# Function to update conversation text area
def update_conversation(user_input, response):
    conversation_text.config(state=tk.NORMAL)
    conversation_text.insert(tk.END, f"You: {user_input}\n")
    conversation_text.insert(tk.END, f"Bot: {response}\n\n")
    conversation_text.config(state=tk.DISABLED)

# Create GUI
root = tk.Tk()
root.title("Conversational Agent")

conversation_text = tk.Text(root, width=50, height=20, state=tk.DISABLED)
conversation_text.pack()

entry = tk.Entry(root, width=50)
entry.pack()

button = tk.Button(root, text="Send", command=on_click)
button.pack()

root.mainloop()
