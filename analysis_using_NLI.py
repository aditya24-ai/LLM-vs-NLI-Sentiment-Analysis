from transformers import pipeline

class SentimentAnalysis:
    def __init__(self):
        self.classifier = pipeline("zero-shot-classification", 'typeform/distilbert-base-uncased-mnli')

        self.labels= ['positive', 'negative', 'neutral',
                     
    "The person expresses positive feelings about the product.",
    "The person expresses negative feelings about the product.",
    "The person expresses neutral feelings about the product."]


    def analyze_sentiment(self, text):
        result = self.classifier(text, candidate_labels=self.labels)
        return result['labels'][0]

def main():
    analyzer = SentimentAnalysis()
    user_input=input("Enter your sentence for sentiment analysis: ")
    sentiment=analyzer.analyze_sentiment(user_input)
    print(f"Sentiment: {sentiment}")
if __name__ == "__main__":
    main()