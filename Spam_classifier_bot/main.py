from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import string

# NLTK setup
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('punkt_tab')

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")

cv = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model (2).pkl', 'rb'))
ps = PorterStemmer()

# Text Preprocessing Function
def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():  
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse("home.html", {"request": request})

@app.post("/predict")
async def predict_spam(request: Request, message: str = Form(...)):
    transformed_message = transform_text(message)
    

    vector_input = cv.transform([transformed_message]).toarray()
    

    prediction = model.predict(vector_input)[0]

    is_spam = True if prediction == 1 else False

    return templates.TemplateResponse("home.html", {
        "request": request, 
        "message": message, 
        "is_spam": is_spam
    })