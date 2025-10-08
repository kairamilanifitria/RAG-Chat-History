from flair.data import Sentence
from flair.models import SequenceTagger

# Load Flair NER model once
tagger = SequenceTagger.load("flair/ner-english-ontonotes-large")

def extract_entities(text: str) -> list:
    sentence = Sentence(text)
    tagger.predict(sentence)
    return [
        {"text": entity.text, "type": entity.tag, "start_pos": entity.start_position, "end_pos": entity.end_position}
        for entity in sentence.get_spans('ner')
    ]
