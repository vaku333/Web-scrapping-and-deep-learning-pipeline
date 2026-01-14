import ssl
import os
from itertools import repeat, groupby
import seaborn as sns
from unittest import skipIf
from pandas import DataFrame
from transformers import pipeline
from deep_translator import GoogleTranslator
from deepface import DeepFace
from urllib.parse import urlparse, parse_qs
import nltk
import nltk.sentiment.vader
import googletrans
import transformers
import sklearn.pipeline
import sklearn.preprocessing
import youtube_transcript_api
from sklearn.feature_extraction.text import TfidfVectorizer
from pytube import YouTube
import moviepy
import speech_recognition as spr
from youtube_transcript_api import YouTubeTranscriptApi, NoTranscriptFound
from googleapiclient.discovery import build
import matplotlib
import numpy
import scipy
import pyAudioAnalysis
from pyAudioAnalysis import audioBasicIO, ShortTermFeatures
from urllib.parse import urlparse, parse_qs
from googletrans import Translator
from transformers import pipeline, AutoTokenizer, AutoModel, AutoModelForSequenceClassification
import traceback
from nltk.tokenize import sent_tokenize
import re
import sys
from indicnlp import common, loader
sys.path.append(r"C:\Users\vvans\PycharmProjects\PythonProject1\indic_nlp_library")
common.set_resources_path(r'C:\Users\vvans\PycharmProjects\PythonProject1\indic_nlp_resources')
from indicnlp.tokenize import indic_tokenize, sentence_tokenize
from transformers import AutoTokenizer, AutoModelForSequenceClassification
loader.load()
import requests
import stanza
stanza.download('hi')
import pandas as pd
import torch
import ssl
import urllib.request
import tiktoken, sentencepiece
url2 = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"
urllib.request.urlretrieve(url2, "lid.176.ftz")
import fasttext
mf= fasttext.load_model('lid.176.ftz')
ssl._create_default_https_context = ssl._create_unverified_context
nltk.download('punkt')
common.set_resources_path("C:\\Users\\vvans\\PycharmProjects\\PythonProject1\\indic_nlp_resources")
# Set up the sentiment pipeline
#model_dir= './models/nlptown/'
print(dir(indic_tokenize),'\n', dir(sentence_tokenize))
def videoid(url):
    try:
        model_flexi = 'cardiffnlp/twitter-xlm-roberta-base-sentiment'
        model_name = 'nlptown/bert-base-multilingual-uncased-sentiment'
        parsed_url = urlparse(url)
        # Extract video ID
        if 'youtu.be' in parsed_url.netloc:
            vid_id = parsed_url.path.lstrip('/')
        else:
            query_param = parse_qs(parsed_url.query)
            vid_id = query_param.get('v', [None])[0]
        try:
            print(vid_id)
            transcripts = YouTubeTranscriptApi.list_transcripts(vid_id)
            transcript1 = transcripts.find_transcript(['hi', 'en'])
            entries = transcript1.fetch()
            full_text1 = ' '.join(entry.text for entry in entries)
            resource_path = r'C:\Users\vvans\PycharmProjects\PythonProject1\indic_nlp_library'
            save_common_fn = common.set_resources_path(resource_path)
            print('transcripts', full_text1)
            lang, prob = mf.predict(full_text1.replace('\n', ' '))
            print('lang', lang)
            print('prob', prob)
            print('Detected language:', lang[0], 'with probability:', prob[0])
            save_file_location = r'C:\Users\vvans\PycharmProjects\PythonProject1\Transcripts'
            output_file = os.path.join(save_file_location, f'{vid_id}.txt')
            with open(output_file, 'w', encoding='UTF-8') as f:
                f.write(full_text1)
                f.seek(0)
            if 'hi' in lang[0] or 'hi-latin' in lang[0] and prob[0]>0.7:
                full_text1 = nltk.sent_tokenize(full_text1)
                #print('full_text_tokenized', full_text1)
                clean_sentences1 = []
                for sent in full_text1:
                    hindi_fillers = r'\b(मतलब|तो|ना|वो|असल में|अब|और|लेकिन|क्योंकि|जैसे)\b'
                    cleaned1 = re.sub(hindi_fillers, '', sent)
                    cleaned1 = re.sub(r'\s+', ' ', cleaned1).strip()
                    clean_sentences1.append(cleaned1)
                #print('clean_sentences\n\n', clean_sentences1)
                chunks = []
                current_chunk = []
                total_words = 0
                max_tokens=400
                i=0
                sentiment_pipline2 = pipeline("sentiment-analysis", model="cardiffnlp/twitter-xlm-roberta-base-sentiment", return_all_scores=True)
                sn_hi= stanza.Pipeline('hi', processors='tokenize', verbose=False)
                all=[]
                for snt in clean_sentences1:
                    hd = []
                    #print(snt)
                    snt = re.sub(r'\s+', ' ', snt).strip()
                    snt = re.sub(r'\[.*?\]', '', snt)  # [music], [applause]
                    snt = re.sub(r'\(.*?\)', '', snt)
                    sent = sn_hi(snt)
                    for sentence in sent.sentences:
                        if len(sentence.text.strip()) < 5:
                            continue
                        sentiment_analysis = sentiment_pipline2(sentence.text.strip(), truncation=True, max_length=max_tokens)
                        if isinstance(sentiment_analysis, list) and isinstance(sentiment_analysis[0], list):
                            try:
                                if not sentiment_analysis:
                                    continue
                                sentiment_analysis = sentiment_analysis[0]
                                sentiment_analysis_dominant = max(sentiment_analysis, key=lambda x: x['score'])
                                hd.append({'Sentence': sentence.text, 'Sentiment': sentiment_analysis_dominant['label'], 'Score': sentiment_analysis_dominant['score']})
                            except Exception:
                                continue
                    all.extend(hd)
                print(all)
                import pandas as pd
                import matplotlib.pyplot as plt
                df = pd.DataFrame(all, columns=['Sentence', 'Sentiment', 'Score'])
                df= df[(df['Score']>0.55)& (df['Sentence'].str.len()>6)]
                print(df)
                summary = (df.assign(weighted_score = df['Score']*df['Score']).groupby('Sentiment', as_index=False).agg(Weighted_Score=('weighted_score', 'sum'), Total_Weights=('Score', 'sum'), Count=('Sentence', 'count')))
                summary["Dominance_%"] = summary["Weighted_Score"] / summary["Weighted_Score"].sum()
                summary['Rank'] = summary['Dominance_%'].rank(ascending=False)
                summary=summary.sort_values('Rank', ascending=False)
                print(summary)
                sns.barplot(data=summary, x='Sentiment', y='Dominance_%')
                plt.xlabel('Sentiment')
                plt.ylabel('Dominance_%')
                plt.figure(figsize=(8, 5))
                plt.show()
                max_results = 100
                API_KEY1 = os.getenv("API_Key")
                if not API_KEY1:
                    raise RuntimeError('API_KEY not set')
                parameters = {'part': 'snippet', 'key': API_KEY1, 'videoId': vid_id,
                              'textFormat': 'plainText', 'max_results': max_results}
                url = "https://www.googleapis.com/youtube/v3/commentThreads"
                resp = requests.get(url, params=parameters)
                comments = []
                if resp.status_code != 200:
                    print(f'failed {resp}')
                data = resp.json()
                for items in data.get('items', []):
                    comment1 = items['snippet']['topLevelComment']['snippet']['textDisplay']
                    comments.append(comment1)
                    if 'nextPageToken' in data and len(comments) < max_results:
                        parameters['pageToken'] = data['nextPageToken']
                    else:
                        continue
                print('comments\n\n\n', comments)
                df1= pd.DataFrame(comments, columns=['cleaned comment1'])
                l2=[]
                tokenizer1 = AutoTokenizer.from_pretrained(model_flexi)
                sentiment_pipline2 = pipeline('sentiment-analysis', model=model_flexi, tokenizer=tokenizer1)
                a= [sentiment_pipline2(i1) for i1 in df1['cleaned comment1']]
                result1 = [item[0] for item in a]
                df_tcl1 = pd.DataFrame(result1)
                df_tcl1.columns = ['label', 'score']
                print(df_tcl1)
                df_tcl2 = df_tcl1.groupby('label')['score'].mean()
                plt.figure()
                plt.bar(df_tcl2.index, df_tcl2.values)
                plt.xlabel('Sentiment')
                plt.ylabel('Average Confidence Score')
                plt.title('Average Sentiment Confidence')
                plt.show()
            elif 'en' in lang[0] and prob[0]>0.7:
                full_text = ' '.join(entry.text for entry in transcript1.fetch())
                tokens = nltk.sent_tokenize(full_text)
                clean_sentences = []
                for entry in tokens:
                    tokens = nltk.sent_tokenize(entry)
                    for sent in tokens:
                        cleaned = re.sub(r'\b(uh|um|you know|like|I mean|so|and|but)\b', '', sent, flags=re.IGNORECASE)
                        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
                        cleaned = cleaned.lower()
                        if cleaned:
                            clean_sentences.append(cleaned)
                print('clean_sentences', clean_sentences)
                chunks = []
                current_chunk = []
                total_words = 0
                max_tokens = 400
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                for snt in clean_sentences:
                    tokenized_sentences= tokenizer.tokenize(snt)
                    if len(tokenized_sentences) + total_words> max_tokens:
                        chunks.append(tokenized_sentences)
                        current_chunk = tokenized_sentences
                        total_words = len(tokenized_sentences)
                    else:
                        current_chunk.extend(tokenized_sentences)
                        total_words += len(tokenized_sentences)
                if current_chunk:
                    chunks.append(current_chunk)
                #print('tokenized_sentences', chunks)
                sentiment_pipline = pipeline('sentiment-analysis', model=model_name, tokenizer=tokenizer)
                results = [sentiment_pipline(chunk) for chunk in clean_sentences]
                #print('Transcripts Sentiment Analysis results\n\n\n', results, '\n\n')
                import pandas as pd
                import matplotlib.pyplot as plt
                flat_results = [items[0] for items in results]
                dataframe= pd.DataFrame(flat_results)
                print(dataframe)
                sentiment_count = dataframe['label'].value_counts()
                sentiment_count.plot(kind='bar', color='g')
                plt.title('Sentiment Frequency Distribution')
                plt.xlabel('Sentiment label')
                plt.ylabel('Sentiment count')
                plt.show()
                url = "https://www.googleapis.com/youtube/v3/commentThreads"
                max_results = 100
                API_KEY= os.getenv("API_Key")
                if not API_KEY:
                    raise RuntimeError('API_KEY not set')
                parameters = {'part': 'snippet', 'key': API_KEY, 'videoId': vid_id,
                              'textFormat': 'plainText', 'max_results': max_results}
                resp = requests.get(url, params=parameters)
                comments = []
                if resp.status_code != 200:
                    print(f'failed {resp}')
                data = resp.json()
                for items in data.get('items', []):
                    comment = items['snippet']['topLevelComment']['snippet']['textDisplay']
                    comments.append(comment)
                    if 'nextPageToken' in data and len(comments) < max_results:
                        parameters['pageToken'] = data['nextPageToken']
                    else:
                        continue
                print('comments\n\n\n', comments)
                comm4 = []
                for comm in comments:
                    comm1 = re.sub(r'http\S+', ' ', comm)
                    comm2 = re.sub(r'@\w+', ' ', comm1)
                    comm3 = re.sub(r'[\n\r]+', ' ', comm2)
                    comm4.append(comm3)
                import pandas as pd
                df_comments = pd.DataFrame(comm4, columns=['cleaned comments'])
                #print(df_comments['cleaned comments'])
                tcl = []
                for cc in df_comments['cleaned comments']:
                    if len(cc) <= 512:
                        tcl.append(cc)
                    else:
                        i = 0
                        strip = []
                        for st in cc.split():
                            if i + len(st) <= 512:
                                strip.append(st)
                            else:
                                tcl.append(' '.join(map(str, strip)))
                df_tcl = pd.DataFrame(tcl, columns=['cleaned comments'])
                # df_tcl[['sentiment', 'sentiment_score']] = df_tcl['cleaned comments'].apply(lambda x: pd.Series((lambda preds: (max(preds, key=lambda d: d['score'])['label'], max(preds, key=lambda d: d['score'])['score']))(sentiment_pipline2(x)[0])))
                tokenizer = AutoTokenizer.from_pretrained(model_flexi)
                Comment_Pipline = pipeline('sentiment-analysis', model=model_flexi, tokenizer=tokenizer)
                results = [Comment_Pipline(item) for item in df_tcl['cleaned comments']]
                result = [item[0] for item in results]
                df_tcl = pd.DataFrame(result, columns= ['label','score'])
                pd.DataFrame(df_tcl)['label'].value_counts(normalize=True)*100
                df_tcl['mean_score']= df_tcl.groupby('label')['score'].mean()
                print(df_tcl)
                sns.barplot(data= df_tcl, x= 'label', y='score', hue='label')
                plt.title('Sentiment Frequency Distribution')
                plt.xlabel('Sentiment label')
                plt.show()
        except NoTranscriptFound:
            print("No auto-generated transcript found in Hindi or English.")
    except Exception as e :
        print("Error occurred:\n", traceback.format_exc())
    import pandas as pd
    cleaned = [{'Label': res['label'], 'Score': round(res['score'], 3)} for res in df_comment]
    print('sentiments converted into dataframes',cleaned)
    import matplotlib.pyplot as plt
    df['label'].value_counts().plot(kind='bar', color='blue', edgecolor='black')
    plt.title('sentiment analysis results')
    plt.ylabel('count')
    plt.xlabel('star rating')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()
if __name__ == '__main__':
    url_list = []
    n = int(input("enter the number of urls you want to insert:"))
    for i in range(1,n+1):
        url = input(f'enter url{i}')
        url_list.append(url)
    for url in url_list:
        print(videoid(url))
