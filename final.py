import tkinter as tk
from tkinter import scrolledtext
from transformers import T5Tokenizer, TFT5ForConditionalGeneration
import tensorflow as tf

# Read conversational data from a text file
def read_conversations(file_path):
    conversations = []
    with open(file_path, 'r') as file:
        for line in file:
            pair = line.strip().split('|')
            if len(pair) == 2:
                conversations.append(pair)
    return conversations

# Function to preprocess data and train the model
def preprocess_and_train(file_path):
    # Read conversational data from the text file
    conversations = read_conversations(file_path)

    # Preprocess the data
    tokenizer = T5Tokenizer.from_pretrained('t5-small')
    train_data = []
    for input_text, target_text in conversations:
        input_sequence = 'translate English to English: ' + input_text
        target_sequence = target_text
        train_data.append((input_sequence, target_sequence))

    # Tokenize the data
    inputs = tokenizer([data[0] for data in train_data], return_tensors='tf', padding=True, truncation=True, max_length=512)
    targets = tokenizer([data[1] for data in train_data], return_tensors='tf', padding=True, truncation=True, max_length=512)

    # Define the model architecture
    model = TFT5ForConditionalGeneration.from_pretrained('t5-small')

    # Define loss and optimizer
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    optimizer = tf.keras.optimizers.Adam()

    # Training loop
    epochs = 5
    for epoch in range(epochs):
        for i in range(len(train_data)):
            with tf.GradientTape() as tape:
                input_ids = inputs['input_ids'][i:i+1]
                target_ids = targets['input_ids'][i:i+1]

                outputs = model(input_ids, labels=target_ids)
                loss = outputs.loss

            gradients = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(gradients, model.trainable_variables))

            if i % 100 == 0:
                print(f'Epoch {epoch + 1}, Step {i}, Loss: {loss[0]:.4f}')

    return model, tokenizer

# Function to generate response
def generate_response(model, tokenizer, input_text):
    input_sequence = 'translate English to English: ' + input_text
    input_ids = tokenizer(input_sequence, return_tensors='tf').input_ids
    outputs = model.generate(input_ids)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response

# GUI function
def run_gui():
    root = tk.Tk()
    root.title("Chatbot GUI")

    # Chat history display
    chat_history = scrolledtext.ScrolledText(root, wrap=tk.WORD, width=40, height=20)
    chat_history.config(state=tk.DISABLED)
    chat_history.tag_config("user", foreground="blue")
    chat_history.tag_config("bot", foreground="red")
    chat_history.grid(row=0, column=0, columnspan=2, padx=10, pady=10)

    # Input text entry
    input_text = tk.Entry(root, width=50)
    input_text.grid(row=1, column=0, padx=10, pady=(0, 10))

    # Send button
    def get_response():
        user_input = input_text.get()
        response = generate_response(model, tokenizer, user_input)
        chat_history.config(state=tk.NORMAL)
        chat_history.insert(tk.END, f"You: {user_input}\n", "user")
        chat_history.insert(tk.END, f"Bot: {response}\n", "bot")
        chat_history.config(state=tk.DISABLED)
        input_text.delete(0, tk.END)

    submit_button = tk.Button(root, text="Send", command=get_response)
    submit_button.grid(row=1, column=1, padx=10, pady=(0, 10))

    # Initialize model and tokenizer
    model, tokenizer = preprocess_and_train('d:/Project/Jarvis/dictionary.txt')

    root.mainloop()

# Run the GUI
run_gui()
