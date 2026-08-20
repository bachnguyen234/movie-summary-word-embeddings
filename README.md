[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-24ddc0f5d75046c5622901739e7c5dd533143b0c8e959d652212380cedb1ea36.svg)](https://classroom.github.com/a/JQWoQ-gK)
# Lab 3: Word Embeddings

## Clusters and Ranked Similarity with a Pre-Trained Embeddings Model

The purpose of this team assignment is to provide an introduction to Word2Vec and other word embeddings models. It is also another opportunity to practice using pandas and to work with a slightly larger dataset of texts than we have encountered in previous assignments. Our learning goals include:

1. Practice using the pandas library to subset a collection of documents
2. Learn how to load a pre-trained word embeddings model using the Gensim library
3. Learn how to evaluate a word embeddings model and use it to find synonyms
4. Learn how to represent an entire document as one embeddings vector
5. Understand cosine similarity and use it as a text similarity metric
6. Encounter unsupervised learning methods by generating document clusters and ranked similarity results

## Background 

Our lab for this week is based on the CMU Movie Summary Corpus, which includes:

- 42,306 movie plot summaries extracted from Wikipedia
- Aligned metadata extracted from Freebase (box office revenue, genre, release date, runtime, and language)
- The original dataset was created in conjunction with the following paper:

David Bamman, Brendan O’Connor, and Noah A. Smith. 2013. "Learning Latent Personas of Film Characters." _Proceedings of the 51st Annual Meeting of the Association for Computational Linguistics_ (Volume 1: Long Papers): 352–361

The full version of this dataset is fairly large, and converting all the columns to tidy data format is a bit tricky, so I have done some pre-processing for you. The pre-processing steps I have already done are as follows:

1. I filtered the metadata DataFrame to include only movies with summaries
2. I filtered the metadata DataFrame to include only movies with a release date after January 1, 1990
3. I filtered the metadata DataFrame to include only movies in English
4. I converted the genres column to series of columns with binary (0, 1) values for each genre label 
5. I filtered the metadata DataFrame to include only movies from the top ten most frequent movie genres in the data
6. I saved the filtered metadata to a CSV file called `movieSummariesSampleTop10Genres.csv`
7. I created a file called `plotSummarySampleTop10Genres.txt` that has plot summaries for only the movies listed in `movieSummariesSampleTop10Genres.csv`.

The movie summaries in `plotSummarySampleTop10Genres.txt` have the structure `wiki_id\tsummary\n`, meaning that each line of the file has a wiki_id, then a tab character, then a summary of a few hundred words, then a newline character. Each wiki_id matches a wiki_id in `movieSummariesSampleTop10Genres.csv`.

## Assignment Setup

To work with these data and answer the questions below, you will need to:

1. Load `movieSummariesSampleTop10Genres.csv` into Python as a DataFrame 
2. Read `plotSummarySampleTop10Genres.txt` into Python (as a dictionary of strings)
3. Download a pre-trained embeddings model (instructions below)
4. Load the model in Python using the Gensim library (instructions below)
5. Convert movie summaries text data to word embeddings values (guidance below)

## Downloading the Model

- Go to http://vectors.nlpl.eu/explore/embeddings/en/models/ and download the first model, which is called `English Wikipedia (enwiki_upos_skipgram_300_2_2021)` 
- The model will download in zip format. You will need to unzip it once you have downloaded it.
- The file is about 500 megabytes zipped and 700 megabytes unzipped, so it may take a while to download depending on your Internet connection

## Loading the Model in Python

Your code to load the model will look something like this:

```
# this code may differ slightly depending on your version of Python and Gensim
import gensim.models

model_location = "223/model.txt"

word_vectors = gensim.models.KeyedVectors.load_word2vec_format(model_location, binary=False)
```

The string value `223/model.txt` assumes you have downloaded and unzipped the model and the folder called `223` is now in the same directory as your Jupyter Notebook. If you named the file something else or have it in a different location, your code will be different.  

To verify that your model loaded correctly, run this line of code:

`word_vectors.most_similar("vacation_NOUN")`

The result should be:

```
[('holiday_NOUN', 0.6600911021232605),
 ('honeymoon_NOUN', 0.6334325671195984),
 ('vacation_VERB', 0.5766247510910034),
 ('holiday_ADJ', 0.5731760859489441),
 ('holiday_VERB', 0.5697567462921143),
 ('resort_NOUN', 0.5328553318977356),
 ('vacationer_NOUN', 0.5270251631736755),
 ('summer_NOUN', 0.5090702176094055),
 ('trip_NOUN', 0.5051864981651306),
 ('holidays_NOUN', 0.5040580630302429)]
```

## Choosing an Alternative Model 

You are welcome to use the model list above but, as you may notice rather quickly, dealing with part-of-speech tags can be difficult. If this proves true for you, you can visit http://vectors.nlpl.eu/repository/ and select an alternative English language model. If you download anything labeled as a Gensim, Global Vectors, or fastText model, you should be able to load it using the Gensim library using a slightly modified version of the code above. (Note that ELMo models will not work with Gensim.)

__Note:__ Please take care in selecting a model because some are trained on lemmas instead of tokens, some have part-of-speech tags like our last model, and some are extremely large files that might take a long time to download and run slowly on some computers.

## Converting Text Data to Word Embeddings

If you followed the directions above, you have already loaded `plotSummarySampleTop10Genres.txt` and converted it to a dictionary of strings, where each key is a wiki_id from the metadata file and each value is a movie summary. Now, using Spacy, complete the following steps:

1. tokenize each text 
2. get part of speech tags for each token
3. convert each text to a Counter with the following structure `{'term_PARTOFSPEECH': count, 'term_PARTOFSPEECH': count, ... }` __Note:__ This step would take a very long time! It is highly recommended that you work with a small subset of texts while writing and testing your code. 
4. Find each unique key in your Counters and a make a dictionary of your corpus vocabulary with the structure `{'term_PARTOFSPEECH': embeddings vector}`. For any `term_PARTOFSPEECH` not found in the embeddings model, leave that 
`term_PARTOFSPEECH` out. 
5. For each document in the corpus (or subset), use the `{'term_PARTOFSPEECH': count`} data to convert each term in the document to a list of word embeddings vectors.
6. For each document, calculate the elementwise sum of all vectors (term_1_array + term_2_array + term_3_array, etc.). Remember to do this in a way that accurately captures each token's count in each document.

__Tip:__ As stated above, the words in model 223 have part of speech tags, which makes it a bit tricky to know what will be in the model. Luckily, You can retrieve the full word list from a `word2vec` keyed vectors object like this:

```
words = list(word_vectors.index_to_key)
```

At the end of this setup process, you should have a list or dictionary of vectors (numpy arrays). Each vector should represent the elementwise sum of all the separate word vectors for a document, and you should have vector data for each document in the corpus (or your testing subset).

## Assignment Components 

The core of this assignment involves comparing movie summaries by genre and date. There are technical requirements related to using a pre-trained word embeddings model, converting text data to word embeddings data, implementing an unsupervised clustering algorithm, and exploring document-to-document similarity using cosine similarity scores and word embeddings data. More specifically, submissions should have the following components: 

__Title__            

- Brief and informative, gives some idea of your core question or topic area. 
- This block should also include your team's name, all students' names, and the date of the submission.

__Introduction__

- Include one or two paragraphs providing an overview of the data set and the purpose of the report. Where did the data come from and what does it show? What questions are you trying to answer?
- Include one paragraph discussing the stakeholders in your data analysis and your ethical concerns or responsibilities using the data and in your analysis. Everyone has ethical considerations, no matter what the dataset or subject matter.

__Embeddings Model Exploration and Validation__

- Load your selected model in this section
- Provide some details describing the movies dataset. What are the observations? What are the key variables you will be looking at? Are there any particular challenges in the data you will need to work through or be aware of during analysis?
- Provide some details describing the pre-trained model you have selected. Why does this seem to be a good model? Are there any particular challenges in the data you will need to work through or be aware of during analysis?
- To begin validating the model, try 5-7 fill-in-the-blank analogy tasks, such as: 

	- france is to paris as ________ is to berlin
	- athens is to greece as ________ is to iraq
	- old is to oldest as ________ is to fastest
	- cloud is to clouds as _________ is to children
 	- cat is to kitten as ________ is to puppy 
	- apple is to tree as _________ is to vine 
	- finger is to hand as _________ is to foot

```
# example of "france is to paris as ________ is to berlin" with model 223
v = word_vectors['france_PROPN'] - word_vectors['paris_PROPN'] + word_vectors['berlin_PROPN']

# here, if germany_PROPN is the top result, the model has given the correct answer
word_vectors.most_similar(v)
```
- Discuss the results of various analogy tasks. How many of the tasks seem to be successful? How many are in the ballpark? Could I apply any rules (i.e. part-of-speech matching) to increase the accuracy rate?

__Code & Results__    

As with previous labs, this section should include numerous chunks of python code with helpful annotations (comments and/or brief markdown cells after each chunk). Remember to show all results in your notebook so they display in the html file you output for the assignment. (Please pay attention to how your output looks after being converted to html.)

For this assignment in particular, make sure you have clearly marked code chunks performing the following:  

1. Use scikit-learn's K Means Clustering class to generate clusters of movie summaries. use your collective judgement to set the model's parameters (n_clusters, init, max_iter, algorithm, etc.)

2. Use any data analytics approaches (qualitative or quantitative) to investigate how movie summaries seem to cluster, considering (for now) only the impact of movie genre and year. Display some results (DataFrames, visuals, etc.) that provide evidence of your generalizations.

3. Choose a genre to look at more closely. Select 5-7 specific movie titles from that genre, read their movie summaries, and formulate some hypotheses about what kinds of movies are likely to be designated most similar to your choices. For example, you might choose thrillers and examine the superhero movie _Iron Man_ (2008). Can we reasonably hypothesize that _Batman_ (1989) would be similar to _Iron Man_? What other movies might be predicted to be similar and why? 

4. Generate ranked similarity results for 5-7 specific movie titles from your target genre by getting document-to-document (vector-to-vector) cosine similarity scores. You can narrow your comparison set by looking only at movies in the same cluster as your initial choice. For example, if you started with _Iron Man_, you would determine which cluster _Iron Man_ was placed into, and then calculate _Iron Man_'s cosine similarity to all other movies in that cluster. Return each result as a DataFrame like this:

| Rank | Movie_Title | Year | ... | Cosine_Similarity |
|---|---|---|---|---|
| 1 | Title | Year | ... | xx.xx |
| 2 | Title | Year | ... | xx.xx |
| 3 | Title | Year | ... | xx.xx |

5. Do some kind of analysis (qualitative or quantitative) to see if other factors beyond genre and year (such as a movie's date, box office returns, runtime, etc.) seem to influence clustering and similarity scores. Display some results (DataFrames, visuals, etc.) that provide evidence of your generalizations.

__Interpretation__

Interpret your output, highlighting the key results and explaining the main takeaways. Make sure you address the following questions:

1. Reflect on how your choice of word embeddings model may have affected your results.

2. Analyze the results of your clustering algorithm. How might your choice of model parameters have affected your results? 

3. Analyze the results of each ranked similarity DataFrame from above. Consider how your selection of a genre and specific titles may have affected your results.

4. Reflect generally on the kinds of similarities that word embeddings seem to recognize or fail to recognize.

__Conclusion__      

- Include one or two paragraphs summing up what you've learned. What does this analysis tell us? What are the strengths/limitations of  this data set? What are the strengths/limitations of this method? What is one future direction you could envision for future data analysts or data collectors?

- Include one or two paragraphs where you and your teammates take a step back and analyze your uses of code. Provide some rationale for choices you've made. Considerations may include performance, human readability, code dependencies, and reproducibility. 

__References__  

List all works cited and consulted. Use proper APA format. (This assignment does not require outside sources, but all sources you draw upon must be given proper credit.)|

## Assessment Criteria 

Submissions will be evaluated on technical content; research and writing; and how well the submission comes together as a whole. The following descriptive rubric will be used when grading.

### Technical Content

- data files imported properly 
- attention is paid to the complexities of the source data (missing data, coded values, sample weighting, etc.)
- submission uses all required code components correctly
- data visualizations are properly coded, sufficiently polished, and used effectively

### Research and Writing

- sufficient attention has been paid to proofreading
- the project is well organized, flows logically, and follows the all formatting guidelines
- the submission's use of language is appropriate for a well-informed, less technical reader

### Big Picture 

- all materials are turned in on time and in the right place
- assignment directions are followed, and all required components are included in the submission

## Assignment Specifications

__Accessing assignment files:__ via Github Classroom (linked on Canvas site)

__Required files:__ Jupyter Notebook (`.ipynb`) file and .html` version (using "Download as" feature)

__How to turn it in__: Upload `.html` file on Canvas; upload Jupyter Notebook (`.ipynb`) file and any imported `.py` files to Github

__Deadline:__ By 11:59 p.m. on Sunday, March 3, 2024