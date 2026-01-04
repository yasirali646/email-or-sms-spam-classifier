import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from string import punctuation

ps = PorterStemmer()

def transform_text(text):
    #Transform the text into lower case
    lower_text = text.lower()
    
    #Transform text into Tokens (chunks) 
    tokenizer_text = nltk.word_tokenize(lower_text)

    transform_words = []
    for word in tokenizer_text:
        # Check if the word is alpha numeric
        # Check if the word is not punctuation mark
        # Check if the word is not English stopwords (e.g. is, are, how)
        if word.isalnum() and not (word in punctuation or word in stopwords.words("english")):

            # Change the word form in 1st form in English
            stem_word = ps.stem(word)
            transform_words.append(stem_word)
    
    return " ".join(transform_words)