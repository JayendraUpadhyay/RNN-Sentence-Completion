# 🧠 RNN Sentence Completion – AI Sentence Generator

An AI-powered Sentence Completion application built using **Deep Learning (LSTM)** that predicts and generates the next words based on the user's input.

The model learns language patterns from a collection of quotes and uses those patterns to generate meaningful sentence continuations.

## 🚀 Live Demo

🌐 **Try the Application:**  
https://rnn-sentence-completion-pcoznmmzkz6k5utc4pyutj.streamlit.app/

## 📌 Project Overview

The objective of this project is to build a next-word prediction system using a Recurrent Neural Network (RNN) architecture.

Using an LSTM-based deep learning model, the application takes a starting sentence or phrase as input and generates a continuation by predicting one word at a time.

## ✨ Features

- **AI-Based Text Generation:** Generates sentence continuations using an LSTM model.
- **Next-Word Prediction:** Predicts the next word based on the input sequence.
- **Interactive Web Interface:** Simple and user-friendly interface built with Streamlit.
- **Custom Input:** Users can enter their own text prompts.
- **Real-Time Generation:** Generates text directly through the deployed application.

## 🏗️ Model Architecture

The project uses an LSTM-based neural network with the following layers:

1. **Embedding Layer:** Converts word tokens into dense vector representations.
2. **LSTM Layer:** Learns sequential patterns and contextual relationships in text.
3. **Dense Layer:** Produces probability scores for possible next words.
4. **Softmax Activation:** Selects the next word based on predicted probabilities.

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Streamlit
- Natural Language Processing (NLP)
- Deep Learning (LSTM)
- Pickle

## 📂 Project Structure

```text
RNN-Sentence-Completion/
│
├── app.py              # Streamlit web application
├── lstm_model.h5       # Trained LSTM model
├── tokenizer.pkl       # Saved text tokenizer
├── max_len.pkl         # Maximum input sequence length
├── requirements.txt    # Project dependencies
└── README.md           # Project documentation
```

## ⚙️ Run Locally

**1. Clone the repository**

```bash
git clone https://github.com/JayendraUpadhyay/RNN-Sentence-Completion.git
```

**2. Navigate to the project directory**

```bash
cd RNN-Sentence-Completion
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app.py
```

## 💡 How It Works

1. Enter a starting sentence or phrase.
2. The input text is tokenized using the saved tokenizer.
3. The LSTM model predicts the next word.
4. The predicted word is added to the input sequence.
5. This process repeats to generate the sentence continuation.

## 🎯 Learning Outcomes

Through this project, I explored:

- Text preprocessing and tokenization.
- Sequence generation for next-word prediction.
- Padding input sequences.
- Word embeddings and LSTM networks.
- Model training and saving.
- Building an interactive application using Streamlit.
- Deploying a deep learning project using GitHub and Streamlit Community Cloud.

## 👨‍💻 Author

**Jayendra Upadhyay**

- GitHub: [@JayendraUpadhyay](https://github.com/JayendraUpadhyay)
- LinkedIn: [Connect with me](https://www.linkedin.com/in/jayendra-upadhyay-13601a37a/)

---

⭐ If you find this project interesting, consider giving it a star!
