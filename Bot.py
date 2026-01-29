import os

class Jarvis:
    def __init__(self):
        self.greetings = ["hi", "hello", "good morning", "hey", "greetings"]
        self.responses = {
            "hi": "Hello! How can I assist you?",
            "hello": "Hi there! How can I help you today?",
            "good morning": "Good morning! How can I help you today?",
            "hey": "Hey! What can I do for you?",
            "greetings": "Greetings! What can I assist you with?"
        }
        self.dictionary_file = "learned_words.txt"
        self.learned_words = {}  # Dictionary to store learned words and their meanings

        # Load learned words from file
        self.load_learned_words()

    def respond(self, message):
        message = message.strip().lower()
        
        if message in self.responses:
            return self.responses[message]
        elif message in self.learned_words:
            return f"The meaning of '{message}' is: {self.learned_words[message]}"
        else:
            return "Sorry, I didn't understand that. Would you like to provide a definition for this word? If yes, please enter it now."

    def provide_feedback(self, word, meaning):
        self.learned_words[word] = meaning
        self.save_learned_words()  # Save updated dictionary to file

    def load_learned_words(self):
        if os.path.exists(self.dictionary_file):
            with open(self.dictionary_file, "r") as file:
                for line in file:
                    word, meaning = line.strip().split(",")
                    self.learned_words[word] = meaning

    def save_learned_words(self):
        with open(self.dictionary_file, "a") as file:
            for word, meaning in self.learned_words.items():
                file.write(f"{word},{meaning}\n")

# Example usage
if __name__ == "__main__":
    bot = Jarvis()

    while True:
        user_input = input("You: ")
        response = bot.respond(user_input)
        print("Bot:", response)
        
        # Prompt user for feedback if the bot didn't understand the input
        if response.startswith("Sorry"):
            print("Bot: Please provide a definition for this word:")
            word = input("You: ")
            print("Bot: Thank you! What is the meaning of this word?")
            meaning = input("You: ")
            bot.provide_feedback(word.lower(), meaning)
            print("Bot: Thank you for the feedback. I will remember it for future interactions.")
