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

# Path to the text file containing conversational data
file_path = 'd:/Project/Jarvis/dictionary.txt'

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

# Function to generate response
def generate_response(input_text):
    input_sequence = 'translate English to English: ' + input_text
    input_ids = tokenizer(input_sequence, return_tensors='tf').input_ids
    outputs = model.generate(input_ids)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response

# Example usage
while True:
    user_input = input("You: ")
    response = generate_response(user_input)
    print("Bot:", response)
