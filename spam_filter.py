import re
import math
import random
from collections import Counter

# --------------------------------
# 1. DATASET
# --------------------------------

emails = [
    # Spam emails
    ("Win a free iPhone now", "spam"),
    ("Congratulations you won a lottery", "spam"),
    ("Claim your free prize today", "spam"),
    ("Get cash immediately click here", "spam"),
    ("Limited offer buy now", "spam"),
    ("You have won free money", "spam"),
    ("Earn money from home easily", "spam"),
    ("Urgent claim your reward now", "spam"),
    ("Free gift waiting for you", "spam"),
    ("Click here to win a prize", "spam"),
    ("Get a free shopping voucher", "spam"),
    ("Exclusive deal buy today", "spam"),
    ("You are selected for a cash reward", "spam"),
    ("Win big money click now", "spam"),
    ("Special offer claim free gifts", "spam"),
    ("Congratulations claim your bonus", "spam"),
    ("Earn extra cash with this offer", "spam"),
    ("Free tickets available today", "spam"),
    ("Get your prize immediately", "spam"),
    ("Lowest price buy now", "spam"),

    # Non-spam emails
    ("Hello how are you today", "ham"),
    ("Please send me the meeting notes", "ham"),
    ("The class starts at nine tomorrow", "ham"),
    ("Can we schedule a meeting today", "ham"),
    ("I will call you in the evening", "ham"),
    ("Please check the attached document", "ham"),
    ("Your assignment is due next week", "ham"),
    ("Thank you for your help", "ham"),
    ("The project meeting is tomorrow", "ham"),
    ("Please reply to my email", "ham"),
    ("Let us discuss the project", "ham"),
    ("I have completed my homework", "ham"),
    ("The report is ready for review", "ham"),
    ("See you at the office tomorrow", "ham"),
    ("Please share the class timetable", "ham"),
    ("Your appointment is confirmed", "ham"),
    ("We will meet after lunch", "ham"),
    ("Please find the meeting schedule", "ham"),
    ("I received your message", "ham"),
    ("The documents are attached", "ham")
]


# --------------------------------
# 2. TEXT PREPROCESSING
# --------------------------------

def preprocess(text):
    words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    return words


# --------------------------------
# 3. NAIVE BAYES CLASSIFIER
# --------------------------------

class NaiveBayes:

    def __init__(self):
        self.word_counts = {}
        self.class_counts = {}
        self.total_words = {}
        self.vocabulary = set()
        self.total_emails = 0

    def train(self, data):

        self.total_emails = len(data)

        for email, label in data:

            if label not in self.word_counts:
                self.word_counts[label] = Counter()
                self.class_counts[label] = 0
                self.total_words[label] = 0

            words = preprocess(email)

            self.class_counts[label] += 1
            self.word_counts[label].update(words)
            self.total_words[label] += len(words)

            self.vocabulary.update(words)

    # Calculate prior probability
    def prior_probability(self, label):

        return self.class_counts[label] / self.total_emails

    # Calculate likelihood with Laplace smoothing
    def likelihood(self, word, label):

        word_count = self.word_counts[label][word]

        vocabulary_size = len(self.vocabulary)

        probability = (
            (word_count + 1) /
            (self.total_words[label] + vocabulary_size)
        )

        return probability

    # Classify a new email
    def predict(self, email):

        words = preprocess(email)

        scores = {}

        for label in self.class_counts:

            # Log prior probability
            score = math.log(self.prior_probability(label))

            # Add log likelihoods
            for word in words:

                if word in self.vocabulary:

                    score += math.log(
                        self.likelihood(word, label)
                    )

            scores[label] = score

        # Convert scores into posterior probabilities
        max_score = max(scores.values())

        exp_scores = {
            label: math.exp(score - max_score)
            for label, score in scores.items()
        }

        total = sum(exp_scores.values())

        probabilities = {
            label: value / total
            for label, value in exp_scores.items()
        }

        prediction = max(probabilities, key=probabilities.get)

        return prediction, probabilities


# --------------------------------
# 4. SPLIT DATA INTO TRAINING
#    AND TESTING DATA
# --------------------------------

def split_data(data):

    random.seed(42)

    spam = [item for item in data if item[1] == "spam"]
    ham = [item for item in data if item[1] == "ham"]

    random.shuffle(spam)
    random.shuffle(ham)

    spam_split = int(len(spam) * 0.75)
    ham_split = int(len(ham) * 0.75)

    train_data = spam[:spam_split] + ham[:ham_split]
    test_data = spam[spam_split:] + ham[ham_split:]

    random.shuffle(train_data)
    random.shuffle(test_data)

    return train_data, test_data


# --------------------------------
# 5. EVALUATE MODEL
# --------------------------------

def evaluate(model, test_data):

    correct = 0

    # Confusion matrix
    # Rows = Actual, Columns = Predicted
    matrix = {
        "spam": {"spam": 0, "ham": 0},
        "ham": {"spam": 0, "ham": 0}
    }

    for email, actual in test_data:

        predicted, probabilities = model.predict(email)

        matrix[actual][predicted] += 1

        if predicted == actual:
            correct += 1

    accuracy = (correct / len(test_data)) * 100

    print("\n========== MODEL EVALUATION ==========")

    print(f"Correct Predictions: {correct}")
    print(f"Total Emails: {len(test_data)}")
    print(f"Accuracy: {accuracy:.2f}%")

    print("\nConfusion Matrix:")
    print("                 Predicted")
    print("              Spam    Ham")
    print(
        f"Actual Spam   {matrix['spam']['spam']:4}    "
        f"{matrix['spam']['ham']:4}"
    )
    print(
        f"Actual Ham    {matrix['ham']['spam']:4}    "
        f"{matrix['ham']['ham']:4}"
    )

    return accuracy


# --------------------------------
# 6. MAIN PROGRAM
# --------------------------------

train_data, test_data = split_data(emails)

# Create and train classifier
model = NaiveBayes()
model.train(train_data)

print("======================================")
print("       BAYESIAN SPAM EMAIL FILTER")
print("======================================")

# Evaluate model
evaluate(model, test_data)


# --------------------------------
# 7. COMMAND LINE INTERFACE
# --------------------------------

while True:

    print("\n--------------------------------------")
    print("Enter an email to check for spam.")
    print("Type 'exit' to close the program.")
    print("--------------------------------------")

    user_email = input("\nEnter Email: ")

    if user_email.lower().strip() == "exit":
        print("Thank you for using Spam Filter!")
        break

    if not user_email.strip():
        print("Please enter a valid email.")
        continue

    prediction, probabilities = model.predict(user_email)

    print("\n========== CLASSIFICATION RESULT ==========")

    if prediction == "spam":
        print("Result: SPAM EMAIL")
    else:
        print("Result: NOT SPAM (HAM)")

    print(
        f"Spam Probability: "
        f"{probabilities['spam'] * 100:.2f}%"
    )

    print(
        f"Non-Spam Probability: "
        f"{probabilities['ham'] * 100:.2f}%"
    )

    print("===========================================")
