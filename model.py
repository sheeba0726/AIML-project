import json
import numpy as np
import random
import pickle
import tensorflow as tf
from tensorflow import keras

import nltk
from nltk.stem.lancaster import LancasterStemmer

stemmer = LancasterStemmer()

# load data
with open("sample.json") as file:
    data = json.load(file)

try:
    with open("input_data.pickle", "rb") as f:
        words, labels, training, output = pickle.load(f)

except:
    words = []
    labels = []
    docs_x = []
    docs_y = []

    for intent in data["intents"]:
        for pattern in intent["patterns"]:
            wrds = nltk.word_tokenize(pattern)
            words.extend(wrds)
            docs_x.append(wrds)
            docs_y.append(intent["tag"])

        if intent["tag"] not in labels:
            labels.append(intent["tag"])

    words = [stemmer.stem(w.lower()) for w in words if w != "?"]
    words = sorted(list(set(words)))
    labels = sorted(labels)

    training = []
    output = []

    out_empty = [0] * len(labels)

    for x, doc in enumerate(docs_x):
        bag = []
        wrds = [stemmer.stem(w.lower()) for w in doc]

        for w in words:
            bag.append(1 if w in wrds else 0)

        output_row = out_empty[:]
        output_row[labels.index(docs_y[x])] = 1

        training.append(bag)
        output.append(output_row)

    training = np.array(training)
    output = np.array(output)

    with open("input_data.pickle", "wb") as f:
        pickle.dump((words, labels, training, output), f)

# =============================
# MODERN MODEL (Python 3.13)
# =============================

model = keras.Sequential([
    keras.layers.Dense(8, input_shape=(len(training[0]),), activation='relu'),
    keras.layers.Dense(8, activation='relu'),
    keras.layers.Dense(len(output[0]), activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.fit(training, output, epochs=200, batch_size=8, verbose=1)

model.save("chatbot_model.h5")

# =============================
# Chat functions
# =============================

def bag_of_words(s, words):
    bag = [0 for _ in range(len(words))]
    s_words = nltk.word_tokenize(s)
    s_words = [stemmer.stem(word.lower()) for word in s_words]

    for se in s_words:
        for i, w in enumerate(words):
            if w == se:
                bag[i] = 1

    return np.array(bag)

def start_chat():
    print("\nBot is ready! type 'quit' to stop")
    while True:
        inp = input("You: ")
        if inp.lower() == "quit":
            break

        results = model.predict(np.array([bag_of_words(inp, words)]), verbose=0)[0]
        results_index = np.argmax(results)
        tag = labels[results_index]

        if results[results_index] < 0.7:
            print("Bot: I didn't understand")
        else:
            for tg in data["intents"]:
                if tg["tag"] == tag:
                    responses = tg["responses"]
            print("Bot:", random.choice(responses))

start_chat()
