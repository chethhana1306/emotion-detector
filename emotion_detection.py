# emotion_detection.py

from ibm_watson import NaturalLanguageUnderstandingV1
from ibm_watson.natural_language_understanding_v1 import Features, EmotionOptions

def emotion_detector(text):
    if not text:
        raise ValueError("Input text cannot be empty")

    # Replace with your own IBM Watson credentials
    API_KEY = "YOUR_IBM_WATSON_API_KEY"
    URL = "YOUR_IBM_WATSON_URL"

    nlu = NaturalLanguageUnderstandingV1(
        version="2021-08-01",
        iam_apikey=API_KEY,
        url=URL
    )

    response = nlu.analyze(
        text=text,
        features=Features(emotion=EmotionOptions())
    ).get_result()

    emotions = response["emotion"]["document"]["emotion"]
    return {k: round(v, 2) for k, v in emotions.items()}
