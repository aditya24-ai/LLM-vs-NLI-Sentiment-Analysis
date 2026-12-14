import dotenv
import os
from openai import OpenAI
dotenv.load_dotenv()

class SentimentAnalysis:
    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("GROQ_API_KEY"),
        base_url = "https://api.groq.com/openai/v1")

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
        response = self.client.chat.completions.create(
            model="openai/gpt-oss-20b",
            temperature=0.1,
            messages=[*self.message,{
                'role': 'user', 'content': text
            }]
        )
        return response.choices[0].message.content

def main():
    analyzer = SentimentAnalysis()
    user_input=input("Enter your sentence for sentiment analysis: ")
    sentiment=analyzer.analyze_sentiment(user_input)
    print(f"Sentiment: {sentiment}")
if __name__ == "__main__":
    main()
