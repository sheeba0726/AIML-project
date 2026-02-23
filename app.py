from flask import Flask, render_template, request, redirect, url_for, session, Response
import sqlite3
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from werkzeug.security import generate_password_hash, check_password_hash

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# -------- Chatbot imports --------
import json
import pickle
import random
import nltk
from nltk.stem.lancaster import LancasterStemmer

stemmer = LancasterStemmer()

app = Flask(__name__)
app.secret_key = "secretkey123"

# ---------- GLOBAL EMOTION VARIABLE ----------
current_emotion = "neutral"

# ---------- Load Emotion Model ----------
emotion_model = load_model("facial_emotion_detection_model.h5")
class_names = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# ---------- Load Chatbot Model ----------
chatbot_model = load_model("chatbot_model.h5")

with open("sample.json") as file:
    chatbot_data = json.load(file)

with open("input_data.pickle", "rb") as f:
    words, labels, training, output = pickle.load(f)

# ---------- Face Detector ----------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ---------- Database ----------
def get_db():
    conn = sqlite3.connect("users.db")
    conn.row_factory = sqlite3.Row
    return conn

def create_table():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password TEXT,
            age TEXT,
            gender TEXT,
            mobile TEXT
        )
    """)
    conn.commit()
    conn.close()

create_table()

# ---------- Chatbot functions ----------
def bag_of_words(s, words):
    bag = [0 for _ in range(len(words))]
    s_words = nltk.word_tokenize(s)
    s_words = [stemmer.stem(word.lower()) for word in s_words]

    for se in s_words:
        for i, w in enumerate(words):
            if w == se:
                bag[i] = 1
    return np.array(bag)

def chatbot_reply(msg):
    results = chatbot_model.predict(
        np.array([bag_of_words(msg, words)]), verbose=0
    )[0]

    results_index = np.argmax(results)
    tag = labels[results_index]

    if results[results_index] < 0.7:
        return "I didn't understand. Tell me more."

    for tg in chatbot_data["intents"]:
        if tg["tag"] == tag:
            responses = tg["responses"]

    return random.choice(responses)

# ---------- QUIZ MODEL LOAD ----------
quiz_model = None

def load_quiz_model():
    global quiz_model
    
    df = pd.read_csv("depressionDataset.csv")
    df = df[['q1','q2','q3','q4','q5','q6','q7','q8','q9','q10','class']]

    # fill missing
    for col in df.columns:
        df[col] = df[col].fillna(df[col].mode()[0])

    x = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.4, random_state=24)

    model = RandomForestClassifier()
    model.fit(x_train, y_train)

    quiz_model = model

load_quiz_model()

# ---------- Home ----------
@app.route("/")
def index():
    return render_template("index.html")

# ---------- Register ----------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        password = generate_password_hash(request.form["password"])
        age = request.form["age"]
        gender = request.form["gender"]
        mobile = request.form["mobile"]

        try:
            conn = get_db()
            conn.execute("""
                INSERT INTO users (username, password, age, gender, mobile)
                VALUES (?, ?, ?, ?, ?)
            """, (username, password, age, gender, mobile))
            conn.commit()
            conn.close()
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            return "Username already exists!"

    return render_template("register.html")

# ---------- Login ----------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        conn = get_db()
        user = conn.execute(
            "SELECT * FROM users WHERE username=?",
            (username,)
        ).fetchone()
        conn.close()

        if user and check_password_hash(user["password"], password):
            session["user"] = username
            return redirect(url_for("dashboard"))
        else:
            return "Invalid Login"

    return render_template("login.html")

@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect(url_for("login"))

    global current_emotion
    emotion = current_emotion

    return render_template(
        "dashboard.html",
        user=session["user"],
        emotion=emotion
    )


# ---------- Emotion Detection ----------
def gen_frames():
    global current_emotion

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    while True:
        success, frame = camera.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            roi = gray[y:y+h, x:x+w]
            roi = cv2.resize(roi, (48, 48))
            roi = roi / 255.0
            roi = roi.reshape(1, 48, 48, 1)

            prediction = emotion_model.predict(roi, verbose=0)
            emotion = class_names[np.argmax(prediction)]
            current_emotion = emotion   # 🔥 store emotion globally
            confidence = np.max(prediction) * 100

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{emotion} ({confidence:.1f}%)",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 0, 0),
                2
            )

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    camera.release()

# ---------- Video Feed ----------
@app.route("/video_feed")
def video_feed():
    if "user" not in session:
        return redirect(url_for("login"))

    return Response(
        gen_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

@app.route("/get_emotion")
def get_emotion():
    global current_emotion
    return current_emotion

# ---------- Chatbot Page ----------
@app.route("/chatbot", methods=["GET", "POST"])
def chatbot():
    if "user" not in session:
        return redirect(url_for("login"))

    reply = ""
    if request.method == "POST":
        msg = request.form["msg"]
        reply = chatbot_reply(msg)

    return render_template("chatbot.html", reply=reply)

# ---------- QUIZ PAGE ----------
@app.route("/quiz", methods=["GET", "POST"])
def quiz():
    if "user" not in session:
        return redirect(url_for("login"))

    # ✅ PASTE QUESTIONS HERE
    questions = [
        "Do you feel sad most of the day?",
        "Do you have trouble sleeping?",
        "Do you feel tired often?",
        "Do you lose interest in activities?",
        "Do you feel hopeless?",
        "Do you feel anxious?",
        "Do you feel lonely?",
        "Do you have trouble concentrating?",
        "Do you feel stressed?",
        "Do you feel low confidence?"
    ]

    result = ""

    if request.method == "POST":
        answers = [
            int(request.form["q1"]),
            int(request.form["q2"]),
            int(request.form["q3"]),
            int(request.form["q4"]),
            int(request.form["q5"]),
            int(request.form["q6"]),
            int(request.form["q7"]),
            int(request.form["q8"]),
            int(request.form["q9"]),
            int(request.form["q10"])
        ]

        prediction = quiz_model.predict([answers])[0]

        if prediction == 1:
            result = "⚠ You may be showing signs of depression. Please talk to someone."
        else:
            result = "😊 You seem mentally healthy. Stay positive!"

    # ✅ MODIFY THIS LINE
    return render_template("quiz.html",
                           questions=questions,
                           result=result)

# ---------- Logout ----------
@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

# ---------- Run ----------
if __name__ == "__main__":
    app.run(debug=True)
