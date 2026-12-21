#Imports
import requests
from bs4 import BeautifulSoup
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

#Websites and keywords
URLS = {
    "basics": "https://www.cisco.com/site/us/en/learn/topics/small-business/networking-basics.html",
    "internet protocol": "https://www.cloudflare.com/learning/network-layer/internet-protocol/",
    "arp": "https://www.fortinet.com/resources/cyberglossary/what-is-arp",
    "ethernet": "https://www.cisco.com/site/us/en/learn/topics/networking/what-is-ethernet.html"}

#Get full text from webpage
def get_page_text(url):
    try:
        res = requests.get(url, timeout=10)
        soup = BeautifulSoup(res.text, "html.parser")

        #Only take paragraphs
        #Filters out header and footer
        paragraphs = soup.find_all("p")
        text = " ".join(p.get_text() for p in paragraphs)

        #Format and return
        text = re.sub(r"\s+", " ", text)
        return text

    #Return error if needed
    except Exception as e:
        return f"Error fetching {url}: {e}"

#Break text into chunks
def chunk_text(text, size = 3):
    sentences = re.split(r'(?<=[.!?]) +', text)
    chunks = []

    #Take sentences and put into chunks of length 20
    for i in range(0, len(sentences), size):
        chunk = " ".join(sentences[i:i+size])
        if len(chunk.split()) > 20:
            chunks.append(chunk.strip())

    return chunks

#Filter out weak sentences
#prases can be updated if needed
def weak_sent(chunk):
    bad_phrases = [
        "in conclusion",
        "for example"
        ]
    #If sentence is less than 5 words flag it as weak
    if len(chunk.split()) < 5:
        return True

    #Check for any bad phrases
    for phrase in bad_phrases:
        if phrase in chunk.lower():
            return True

    return False

#Boost answers w other keywords
def definition_bonus(chunk, question):
    q = question.lower()
    c = chunk.lower()

    #Checks if user is asking a question
    if "what is" in q or "definition" in q:
        if " is " in c:
            return 0.2
    return 0

#Boost important words
def expand_query(question):
    words = question.split()
    #If word is less than 3 chraacters, drop it
    important = [w for w in words if len(w) > 3]
    #Take original sentence and append strong words twice
    return question + " " + " ".join(important * 2)

#Load all website content
print("Loading websites...")

all_chunks = []

#Get text+chunks, if not weak sentence, append to all_chunks
for url in URLS.values():
    text = get_page_text(url)
    chunks = chunk_text(text)

    for c in chunks:
        if not weak_sent(c):
            all_chunks.append(c)

#Print out to let user know all + how many chunks were loaded
print(f"Loaded {len(all_chunks)} chunks.\n")

#Use tf-idf method instead of score method from before
#to determine what text from webpage is best
#Initialize it once here
vectorizer = TfidfVectorizer(stop_words = 'english')
chunk_vectors = vectorizer.fit_transform(all_chunks)

#Chatbot
def chatbot(question):
    #Call method to get important words
    expanded = expand_query(question)

    #Convert question into vector
    #then compare question vector
    #produces similarity score for each, closer to 1 = better
    question_vec = vectorizer.transform([expanded])
    similarities = cosine_similarity(question_vec, chunk_vectors)[0]

    #Get top 3 results
    top_res = similarities.argsort()[-3:][::-1]

    results = []
    for idx in top_res:
        #Takes similarity score, adds def bonus 
        score = similarities[idx] + definition_bonus(all_chunks[idx], question)

        #Only keep chunks w a score above .15
        if score > 0.20:
            results.append(all_chunks[idx])

    #If nothing, return 
    if not results:
        return "I couldn't find a good answer."

    return "\n\n".join(results)
    
#Intro
print("Simple chatbot V3")

#Chat loop
while True:
    user_input = input("You: ")

    if user_input.lower() == "quit":
        break

    response = chatbot(user_input)
    print("\nBot: ", response, "\n")
    
    
