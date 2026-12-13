def tokenize(text):
    text = text.lower()
    text = ''.join(ch if ch.isalnum() else ' ' for ch in text)
    return text.split()