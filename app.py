import streamlit as st
import pickle as pkl
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import pad_sequences
model=load_model('POS_TAGGER.keras')
with open('tokenizer.pkl','rb') as f:
  tokenizer=pkl.load(f)
maxlen=159
restore_words={1: 'NOTHING',
 2: 'noun',
 3: 'punct',
 4: 'verb',
 5: 'pron',
 6: 'adp',
 7: 'det',
 8: 'adj',
 9: 'aux',
 10: 'propn',
 11: 'adv',
 12: 'cconj',
 13: 'part',
 14: 'num',
 15: 'sconj',
 16: 'sym',
 17: 'intj',
 18: 'x'}
def generate_tags(seed_text):
  text=seed_text
  seq=tokenizer.texts_to_sequences([text])[0]
  padded=pad_sequences([seq],maxlen=maxlen,padding='post')
  pred=model.predict(padded,verbose=0)
  pred=np.argmax(pred,axis=-1)
  pred=pred.reshape(-1)
  tagged=list(map(lambda i,j :(j,restore_words.get(i,'Not found')),pred,text.split()))
  return tagged

st.title("POS TAGGER")
seed_text=st.text_input("Enter the sentence:","Hello world")
if st.button("Generate"):
  container=st.container(border=True)
  tagged=generate_tags(seed_text)
  container.success(tagged)