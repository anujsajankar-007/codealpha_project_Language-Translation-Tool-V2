 # Language Translation Tool V2

### AI-Powered Multilingual Translation Application

A web-based language translation application developed using Python, Streamlit, PyTorch, and Meta's M2M100 multilingual Transformer model.

[**Live Demo**](https://codealphaprojectlanguage-translation-tool-v2-jprq5awa4euukwr7f.streamlit.app/) | **[GitHub Repository](https://github.com/anujsajankar-007/codealpha_project_Language-Translation-Tool-V2)&#x20;**

---

## 1. Project Overview

Language Translation Tool V2 is an AI-powered web application designed to simplify multilingual communication through neural machine translation.

The application integrates Meta's M2M100 multilingual sequence-to-sequence Transformer model with the Hugging Face Transformers library to translate text between supported languages.

Developed using Python and Streamlit, the application provides an interactive interface with automatic source-language detection and SQLite-based translation history management.

The project demonstrates the practical integration of Natural Language Processing (NLP), pretrained deep learning models, and database management in a deployable web application.

## 2. Key Features

- **Multilingual Translation:** Translate text between languages supported by the M2M100 model.
- **Automatic Language Detection:** Identify the source language using Langdetect.
- **Neural Machine Translation:** Generate translations using a pretrained Transformer model.
- **Translation History:** Maintain previous translation records using SQLite.
- **Interactive User Interface:** Access translation functionality through a Streamlit web application.
- **Persistent Data Storage:** Store translation records using an SQLite database.

## 3. Technology Stack

| Technology                | Purpose                                 |
| ------------------------- | --------------------------------------- |
| Python                    | Core application development            |
| Streamlit                 | Interactive web interface               |
| PyTorch                   | Deep learning model execution           |
| Hugging Face Transformers | Model integration and inference         |
| Meta M2M100               | Multilingual neural machine translation |
| Langdetect                | Automatic language identification       |
| SentencePiece             | Text tokenization                       |
| SQLite                    | Translation history management          |

## 4. System Architecture

The application follows a modular workflow connecting user input, language identification, neural machine translation, and database operations.

```text
                 USER INPUT
                      |
                      v
             STREAMLIT INTERFACE
                      |
                      v
           LANGUAGE IDENTIFICATION
                 (Langdetect)
                      |
                      v
               TEXT TOKENIZATION
               (M2M100 Tokenizer)
                      |
                      v
           NEURAL MACHINE TRANSLATION
                 (M2M100 Model)
                      |
                      v
              TRANSLATED OUTPUT
                      |
                      v
                SQLITE DATABASE
              (Translation History)
```

## 5. Repository Structure

```text
Language_Translation_Tool_V2/
|
|-- app.py
|   Main Streamlit application and translation workflow
|
|-- database.py
|   SQLite database operations
|
|-- requirements.txt
|   Project dependencies
|
|-- README.md
|   Project documentation
|
|-- .gitignore
|   Git exclusion rules
|
|-- .git/
    Git version control metadata
```

### Core Components

- **app.py:** Implements the Streamlit interface, language detection, model integration, and translation functionality.
- **database.py:** Handles database connectivity and translation history operations.
- **requirements.txt:** Defines the Python dependencies required to run the application.
- **.gitignore:** Excludes virtual environments, database files, and unnecessary generated files from version control.

## 6. Installation and Setup

Follow the instructions below to run the application locally.

### Prerequisites

- Python 3.x
- Git
- Internet connectivity for downloading dependencies and the pretrained model

### Step 1: Clone the Repository

```bash
git clone https://github.com/anujsajankar-007/codealpha_project_Language-Translation-Tool-V2.git
```

### Step 2: Navigate to the Project Directory

```bash
cd codealpha_project_Language-Translation-Tool-V2
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the virtual environment.

**Linux / macOS**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
streamlit run app.py
```

Open the following URL in your browser:

```text
http://localhost:8501
```

The application will now be accessible locally.

## 7. Translation Workflow

The application processes translation requests through the following stages:

1. **User Input:** The user enters the text to be translated.
2. **Language Detection:** Langdetect identifies the source language when automatic detection is used.
3. **Tokenization:** The M2M100 tokenizer converts the input text into model-compatible tokens.
4. **Translation:** The pretrained M2M100 model generates the translated output.
5. **Result Display:** The translated text is presented through the Streamlit interface.
6. **History Management:** Translation records are maintained using SQLite database operations.

## 8. AI Model Information

| Model Attribute         | Details                                       |
| ----------------------- | --------------------------------------------- |
| Model Family            | M2M100                                        |
| Model Developer         | Meta AI                                       |
| Architecture            | Multilingual Sequence-to-Sequence Transformer |
| Model Integration       | Hugging Face Transformers                     |
| Deep Learning Framework | PyTorch                                       |
| Primary Application     | Neural Machine Translation                    |

M2M100 is a multilingual neural machine translation model designed to support direct translation between multiple languages, including non-English language pairs.

The model and tokenizer are integrated into the application through the Hugging Face Transformers library.

## 9. Deployment

The application is deployed using Streamlit Community Cloud.

| Deployment Attribute | Details                                                                                                     |
| -------------------- | ----------------------------------------------------------------------------------------------------------- |
| Hosting Platform     | Streamlit Community Cloud                                                                                   |
| Source Code          | GitHub                                                                                                      |
| Application Name     | Language Translation Tool V2                                                                                |
| Live Application     | [Launch Application](https://codealphaprojectlanguage-translation-tool-v2-jprq5awa4euukwr7f.streamlit.app/) |

## 10. Future Enhancements

Potential improvements to extend the application's functionality include:

- Integration of speech-to-text and text-to-speech capabilities.
- Downloadable translation results.
- Enhanced translation history search and management.
- Improved model inference performance and resource optimization.
- Additional language support where supported by the model.
- Improvements to interface accessibility and user experience.

## 11. Author

**Anuj Sajankar**

B.Tech – Computer Science and Engineering

- **GitHub:** [anujsajankar-007](https://github.com/anujsajankar-007)
- **LinkedIn:** [Anuj Sajankar](https://linkedin.com/in/anuj-sajankar-21685a394)

## 12. License

No separate open-source license has currently been specified for this repository. All rights remain with the respective copyright holders.

---

**Language Translation Tool V2**

Developed using Python, Deep Learning, and Natural Language Processing.
