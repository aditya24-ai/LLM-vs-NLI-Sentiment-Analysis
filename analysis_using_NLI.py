import dotenv
import os
from openai import OpenAI
from transformers import pipeline
dotenv.load_dotenv()

class SentimentAnalysis:
    def __init__(self):
        self.classifier = pipeline("zero-shot-classification", 'typeform/distilbert-base-uncased-mnli')

        self.message=[
            {
    'role': 'system',
    'content': '''
    You are a strict sentiment analysis model.

    Classify the user's text into exactly one of these categories:

    - positive: The text expresses satisfaction, happiness, or appreciation.
    - negative: The text expresses dissatisfaction, anger, disappointment, or criticism.
    - neutral: The text expresses neither positive nor negative sentiment.

    Rules:
    1. Consider the meaning of the entire sentence.
    2. Pay attention to negative words such as worst, bad, terrible, hate.
    3. Do not assume a product review is positive.
    4. Return ONLY one word: positive, negative, or neutral.
    '''
}
        ]

    def analyze_sentiment(self, text):
        labels=['positive', 'negative', 'neutral']
        result = self.classifier(text, ["positive", "negative", "neutral"])
        return result

def main():
    analyzer = SentimentAnalysis()
    user_input=input("Enter your sentence for sentiment analysis: ")
    sentiment=analyzer.analyze_sentiment(user_input)
    print(f"Sentiment: {sentiment}")
if __name__ == "__main__":
    main()
