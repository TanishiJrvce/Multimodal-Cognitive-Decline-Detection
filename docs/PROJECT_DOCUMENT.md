# Explainable Multimodal Learning of Cognitive Decline Trajectories from Longitudinal Spontaneous Speech

**Course:** Artificial Neural Networks and Deep Learning (AI253IA), RV College of Engineering

**Team:** Shrey Ritesh Madapurath, Tanishi Jain and Udit H

**Mentor:** Prof. Suchi Laad

This document explains the complete project in simple language, from the problem and the data to the models, the results and their limits. It can be read from beginning to end without looking at the code, because the commands and the folder details are kept separately in [Section 15](#15-running-the-project).

## Contents

1. [The Project in Brief](#1-the-project-in-brief)
2. [Problem Statement](#2-problem-statement)
3. [Objectives and Scope](#3-objectives-and-scope)
4. [Literature Review and Gap Identification](#4-literature-review-and-gap-identification)
5. [Dataset](#5-dataset)
6. [System Architecture](#6-system-architecture)
7. [Methodology: Preparing the Data](#7-methodology-preparing-the-data)
8. [Methodology: The Three Models](#8-methodology-the-three-models)
9. [Methodology: Training, Testing and State Discovery](#9-methodology-training-testing-and-state-discovery)
10. [Tools and Techniques](#10-tools-and-techniques)
11. [Performance Analysis](#11-performance-analysis)
12. [Prototype](#12-prototype)
13. [Challenges and Limitations](#13-challenges-and-limitations)
14. [Conclusion and Future Work](#14-conclusion-and-future-work)
15. [Running the Project](#15-running-the-project)
16. [Common Questions](#16-common-questions)
17. [Glossary](#17-glossary)
18. [References](#18-references)

---

## 1. The Project in Brief

Dementia slowly changes the way a person speaks. This project studies those changes using public interviews of the same people recorded at different times, and it uses deep learning to examine both how a person speaks and what the person says.

The project was developed in three stages, and each stage was built because of what the previous one showed.

| Stage | Main Idea | What It Showed |
|---|---|---|
| Baseline Fusion Model | Sound, language and measured features are combined for a whole recording, and the network also learns the order in time. | It was the best at ordering recordings in time, although it separated the two groups only slightly better than chance. |
| Segment-Level Model | Each recording is divided into short windows, so the model can look at smaller parts of the speech. | Classification improved, but a simple classifier performed better than the larger network. |
| Improved Speech Model | Larger pretrained speech encoders are used with a simple classifier. | It gave the best classification of speakers, although it did not learn the order in time. |

The main results are given below, and Section 11 explains each of them in detail.

| Question | Answer |
|---|---|
| Can the system separate speakers with dementia from comparison speakers? | Yes, with an average accuracy of **78.4%** on speakers it had never heard. |
| Can it place the recordings of a person in the correct order? | The baseline fusion model did so **70.3%** of the time, where 50% is chance. |
| Does speech fall into separate intermediate states? | No, because a single state was preferred in **24 of the 25** rounds. |
| Is one model best at everything? | No, since the best classifier and the best time-ordering model are different. |

The names used inside the repository are slightly different. There, the baseline fusion model is called V2, the segment-level model is called V3 and the improved speech model is called V4. An earlier version called V1 is also kept, but its results were replaced after the testing method was corrected.

---

## 2. Problem Statement

Dementia gradually affects the way a person speaks. Pauses may become longer, speech may slow down and the choice of words may become limited, and some of these changes can begin years before the symptoms are reported. However, many existing systems study only one recording of each person and simply decide whether dementia is present. As a result, they cannot show how the speech of the same person changes over time.

Therefore, there is a need for a system that learns from several recordings of a person and studies both the sound and the language. Such a system should work even when exact medical records are not available, compare each person with their own earlier speech and explain its results in terms that people can understand.

**Research question:** Can the sound and language of speech, trained with approximate time information and comparisons within the same person, capture changes related to dementia and reveal reproducible intermediate speech states?

---

## 3. Objectives and Scope

### Objectives

1. Build a deep learning system that combines the sound of speech with the language used in it.
2. Distinguish speakers with dementia from comparison speakers, using people the model has never heard before.
3. Learn how speech changes over time by comparing earlier and later recordings of the same person.
4. Examine whether speech naturally falls into separate intermediate states.
5. Explain which speech characteristics influence the results.

### Scope

- The project uses DementiaNet, which is a public collection of interviews with well-known people.
- The dates are approximate and refer to reported symptoms, so the system does not predict an exact date of onset.
- The dataset has no memory test scores and no label for mild cognitive impairment, so the project does not claim to detect either of them.
- The scores are meant for research, and they do not replace a medical diagnosis or measure clinical severity.

---

## 4. Literature Review and Gap Identification

| Ref. | Work | What It Did | Limitation for Our Purpose |
|---|---|---|---|
| [1] | de la Fuente Garcia et al., 2020 | It reviewed 51 studies that use speech and language to monitor Alzheimer's disease. | It is a review, so it does not provide a model that follows a person over time. |
| [2] | Fraser et al., 2016 | It used handcrafted features from picture descriptions and reached an accuracy of over 81%. | Every sample is judged separately. |
| [3] | Luz et al., 2020 (ADReSS) | It released a balanced dataset with common baselines, so methods can be compared fairly. | It does not contain a sequence of recordings for each person. |
| [4] | Balagopalan et al., 2020 | It found that a fine-tuned language model performed better than handcrafted features. | The order of the speech samples in time is not considered. |
| [5] | Eyigoz et al., 2020 | It predicted later Alzheimer's disease from written descriptions with an AUC of 0.74. | It uses written text, so the sound of the voice is not studied. |
| [6] | Berisha et al., 2015 | It found language changes in press conferences years before a diagnosis. | Only two speakers are compared, and only their transcripts are used. |
| [7] | Chen et al., 2022 (WavLM) | It learned general speech representations from a large collection of unlabelled speech. | It is a general model and is not designed to study dementia. |
| [8] | Radford et al., 2023 (Whisper) | It trained a reliable speech recognition model on 680,000 hours of audio. | It is designed for transcription, so its value for dementia research has to be tested. |

These studies leave several gaps, and the project responds to each of them as shown below.

| Gap in Existing Work | Our Response |
|---|---|
| Many studies judge one recording at a time and do not follow a person. | Earlier and later recordings of the same person are compared during training. |
| Work on early change depends on written text or on very few speakers. | Spontaneous speech from 141 speakers is studied, including recordings made before the symptoms. |
| Sound and language are often examined separately. | Both are combined in one network, and the contribution of each is measured. |
| Clinical scores are not always available. | The approximate order in time is used instead, so no clinical stage has to be invented. |
| Possible intermediate states are not examined. | Different numbers of states are compared, and no fixed set of stages is assumed. |

---

## 5. Dataset

### 5.1 Speakers and Recordings

DementiaNet contains public interviews, so the speech is spontaneous and not read from a script. The project uses every recording listed in the training and validation lists of the dataset.

| Group | Speakers | Recordings |
|---|---:|---:|
| Dementia | 80 | 126 |
| Comparison | 61 | 149 |
| **Total** | **141** | **275** |

Each speaker has between one and three recordings, with an average of about two. The recordings last 55 seconds on average and range from 8.5 to 162 seconds, which gives about 4.2 hours of speech in total. Most of the original files are stereo and recorded at 44.1 kHz.

### 5.2 Time Information

Each dementia recording belongs to an approximate period before or after the reported symptoms.

| Period | Recordings | Speakers |
|---|---:|---:|
| 10 to 15 years before symptoms | 27 | 25 |
| 5 to 10 years before symptoms | 31 | 30 |
| 0 to 5 years before symptoms | 44 | 37 |
| After symptoms | 24 | 23 |

A speaker can appear in more than one period, so the speaker column does not add up to 80. Only **31 speakers** have recordings from at least two different periods, and they are the ones used to study change over time. When two recordings come from the same period, their order is not known, so they are never compared.

The periods were checked against the original details of the dataset, and 79 of the 82 ordered recordings were confirmed. The remaining three depend only on the label in the recording name.

### 5.3 Who the Speakers Are

| Detail | Dementia Group | Comparison Group |
|---|---|---|
| Men | 65 | 50 |
| Women | 14 | 11 |
| Gender not recorded | 1 | 0 |
| Caucasian or White speakers | 67 of 80 | 53 of 61 |

The most common conditions are Alzheimer's disease with 39 speakers and unspecified dementia with 31 speakers. The rest have Lewy body dementia, Parkinson's disease or primary progressive aphasia. Most speakers are men and most are well known, so the results may not apply equally to other people.

The comparison speakers were selected partly because they lived long lives without dementia. As a result, birth year differs between the two groups, and this is an important concern that Section 11.7 examines.

---

## 6. System Architecture

The recording passes through a sound path, a language path and a quality path. These paths meet in the learning stage, which then produces the outputs.

```mermaid
flowchart LR
    subgraph I[Input]
        A[Interview Recording]
        B[Speaker Details<br/>Group and Time Period]
    end
    subgraph P[Preparation]
        C[Audio Cleaning<br/>16 kHz, Single Channel]
        D[Speech to Text<br/>Whisper]
        E[Quality Check<br/>Noise and Loudness]
        F[Order of Recordings<br/>Same Speaker Only]
    end
    subgraph R[Representation]
        G[Speech Embeddings<br/>WavLM and Whisper]
        H[Text Embeddings<br/>BERT]
        J[Measured Features<br/>Timing, Voice, Language]
        K[Earlier and Later Pairs]
    end
    subgraph L[Learning]
        M[Model]
    end
    subgraph O[Output]
        N[Group Prediction]
        Q[Speech Change Score]
        S[Explanation]
        T[Personal Trajectory<br/>and Speech States]
    end
    A --> C
    C --> D
    A --> E
    B --> F
    C --> G
    D --> H
    C --> J
    D --> J
    E -->|Quality effect removed| M
    F --> K
    G --> M
    H --> M
    J --> M
    K --> M
    M --> N
    M --> Q
    M --> S
    Q --> T
```

This diagram shows the complete system, although each model uses only a part of it. The group and the time period are used for learning and testing, and they are never given to the model as an input.

| Part | Baseline Fusion | Segment-Level | Improved Speech |
|---|---|---|---|
| Unit studied | Whole recording | 10-second windows | 30-second windows, summarised for the recording |
| Sound | WavLM Base | WavLM Base, 13 layers | WavLM Base, WavLM Large, Whisper Medium and Whisper Large |
| Language | BERT | BERT for each window | Not used |
| Measured features | Up to 37 | Not used | Not used |
| Learns order in time | Yes, in the joint version | Yes, in the joint version | No |
| Trained part | Small neural network | Small neural network with pooling | Logistic regression |

---

## 7. Methodology: Preparing the Data

### 7.1 Overall Workflow

```mermaid
flowchart TD
    A[1. Data Collection<br/>275 Recordings, 141 Speakers] --> B[2. Audio Preparation]
    B --> C[3. Quality Measurement]
    C --> D[4. Transcription]
    D --> E[5. Feature Extraction]
    E --> F[6. Speaker Separation<br/>Training and Test Groups]
    F --> G[7. Model Training]
    G --> H[8. State Discovery]
    H --> I[9. Performance Analysis<br/>25 Rounds of Testing]
    I --> J[10. Explanation]
```

### 7.2 Audio Preparation

The original files differ in their format, so every recording is first brought to the same form. The two channels are averaged into one, any constant offset is removed and the audio is converted to 16 kHz, which is the rate expected by the pretrained models. The loudness is then scaled, so the highest point of each recording reaches the same level.

### 7.3 Quality Measurement

Older interviews may contain more noise than recent ones, and a model could learn this difference instead of learning about speech. To check this, five quality measures are calculated from the original audio before it is converted.

| Measure | Meaning |
|---|---|
| Signal-to-noise estimate | The difference between the loud and the quiet parts of the recording |
| Loudness | The average level of the recording |
| Peak | The highest level reached |
| Bandwidth | The frequency below which 99% of the energy is found |
| Duration | The length of the recording |

These measures are not used to predict dementia in the main models. They are used to build a reference model, to remove features that mainly reflect quality and to remove the effect of quality from the speech representations.

### 7.4 Transcription

Whisper converts the speech to text and gives the starting and ending time of every word. Speech recognition systems usually clean up hesitations, so a prompt containing words such as "um" and "uh" is given to encourage the model to keep them. This matters because fillers and repetitions may carry useful information about the speaker.

The segment-level model uses transcripts from the small English version of Whisper. The baseline model uses an earlier set of transcripts, and the exact version of Whisper that produced it could not be confirmed. The two sets agree closely on the number of words, although they differ more on fillers and repetitions.

### 7.5 Measured Features

A total of 50 features are measured from each recording, and they belong to four families.

| Family | Measured | Features |
|---|---:|---|
| Timing | 6 | Speech rate, articulation rate, number of pauses, total pause time, average pause length and share of time spent in pauses |
| Voice | 6 | Average pitch, variation in pitch, range of pitch, jitter, shimmer and harmonics-to-noise ratio |
| Spectral | 28 | Spectral centroid, spectral flatness, and the average and variation of 13 mel-frequency coefficients |
| Language | 10 | Two measures of word variety, two filler measures, immediate repetition, word-pair repetition, number of words, words per minute, sentence length and number of sentences |

A gap between two words is counted as a pause only when it is long enough and the audio in that gap is actually quiet. This prevents music or background noise from being counted as silence.

### 7.6 Feature Screening

The 50 features are not all used directly, since some mainly reflect the recording quality and others repeat the same information.

```mermaid
flowchart LR
    A[50 Measured Features] --> B{Strongly Related to Quality?<br/>Correlation Above 0.5}
    B -->|Yes| X[Removed]
    B -->|No| C{Nearly the Same as<br/>Another Feature?<br/>Correlation Above 0.9}
    C -->|Yes| X
    C -->|No| D[35 to 37 Selected Features]
```

The screening is repeated in every round using only the training speakers, so the test speakers never influence the choice of features. For this reason, the number of selected features changes slightly between rounds and stays between 35 and 37.

### 7.7 Embeddings

An embedding is a list of numbers that represents a piece of speech or text, and similar inputs receive similar embeddings.

- **WavLM** is a speech model, so its embedding describes how something is said.
- **Whisper** is a speech recognition model. Its encoder also produces useful speech representations, so the improved model uses them directly.
- **BERT** is a language model, so its embedding describes what is said.

The weights of these models remain frozen. They were trained on very large collections, and training them again on 141 speakers would make them memorise the speakers instead of learning general patterns.

---

## 8. Methodology: The Three Models

### 8.1 Baseline Fusion Model

This model receives one speech embedding, one text embedding and the measured features for the whole recording.

```mermaid
flowchart LR
    A[Speech Embedding<br/>768 Values] --> D[Encoder<br/>64 Values]
    B[Text Embedding<br/>768 Values] --> E[Encoder<br/>64 Values]
    C[Measured Features<br/>Up to 37 Values] --> F[Encoder<br/>64 Values]
    D --> G[Shared Layer<br/>192 to 64 Values]
    E --> G
    F --> G
    G --> H[Group Head<br/>Dementia or Comparison]
    G --> I[Progression Head<br/>Speech Change Score]
    H --> J[Classification Loss]
    I --> K[Ranking Loss]
    J --> L[Joint Training]
    K --> L
```

Each input has its own encoder, so a long embedding does not dominate the shorter set of measured features. An encoder contains normalisation, dropout, one linear layer and a GELU activation. The network is kept small, with roughly 116,000 trainable weights, because only 141 independent speakers are available.

The two heads are separate for an important reason. Belonging to the dementia group does not mean that speech has already changed in every recording, so the group prediction and the speech change score should not be forced to be the same.

### 8.2 Learning from Time

The dataset gives an approximate period and not an exact date, so only the order of two recordings is used. This is called weak supervision, because the information is useful but not precise.

```mermaid
flowchart TD
    A[Recordings of One Person<br/>Dementia Group] --> B{Different Time Periods?}
    B -->|No| C[Pair Is Not Used]
    B -->|Yes| D[Earlier and Later Pair]
    D --> E[Both Are Scored by the Same Network]
    E --> F{Is the Later Score Higher?}
    F -->|Yes| G[Small Penalty]
    F -->|No| H[Larger Penalty]
    G --> I[Network Is Updated]
    H --> I
    I --> J[Next Pair Is Taken]
    J --> E
```

The total loss combines the two tasks, and the ranking part is given half the weight of the classification part.

$$L = L_{\text{group}} + 0.5 \cdot \text{mean}\left(\log\left(1 + e^{-(s_{\text{later}} - s_{\text{earlier}})}\right)\right)$$

Here, $s$ is the speech change score. When the later recording has a much higher score, the second part becomes almost zero, and it grows when the order is wrong. The network is therefore encouraged to score later speech higher, but it is not forced to do so, since decline is not always steady.

To measure the value of time information, the same network is also trained with this part switched off. The only difference between the two versions is the learning from time, so they can be compared fairly.

### 8.3 Segment-Level Model

A whole recording gives only one average, which can hide a short but meaningful change. The second model therefore divides each recording into windows of 10 seconds that begin every 5 seconds. The windows overlap, so a pause at the edge of one window is still seen in full by the next. In total, 2,865 windows were obtained.

```mermaid
flowchart LR
    A[Recording] --> B[10-Second Windows<br/>Up to 32]
    B --> C[WavLM<br/>13 Layers Are Blended]
    B --> D[BERT<br/>Words in the Window]
    C --> E[Window Encoder<br/>64 Values]
    D --> E
    E --> F[Pooling<br/>Attention or Mean]
    F --> G[Group Prediction]
    F --> H[Speech Change Score]
```

- **Layer blending:** WavLM has 13 layers of output, and the network learns how much importance to give to each of them.
- **Attention pooling:** The network gives a weight to every window, so some windows can count more than others.
- **Mean pooling:** Every window counts equally. This version was trained under the same conditions, so any difference between the two comes only from the way the windows are combined.
- **Windows with little speech:** When a window contains fewer than three words, its text is ignored and only the sound is used.

A **simple classifier on WavLM** was also tested at this stage. It averages the middle layers of WavLM over all the windows, reduces them to 20 values and applies logistic regression. It helps to show whether the larger network is really needed.

### 8.4 Improved Speech Model

The earlier results showed that a good speech representation mattered more than a complex network. The third model therefore uses larger pretrained encoders and trains only a simple classifier on top of them.

```mermaid
flowchart TD
    A[Recording] --> B[Main Speaker Found<br/>Voice Similarity]
    A --> C[Speech Encoders<br/>30-Second Windows]
    B --> D[Speech Summary]
    C --> D
    D --> E[Adjustment<br/>Effect of Quality Is Removed]
    E --> F[Balanced Blocks<br/>Fixed Share for Each Block]
    F --> G[Classifier<br/>Score for Each Recording]
    G --> H[Speaker Pooling<br/>Recordings Are Averaged]
    H --> I[Final Prediction]
```

**Finding the main speaker.** The interviewer may also be heard in a recording, so a speaker verification version of WavLM compares the voice at each moment with the main voice of the recording. The parts that sound like the main speaker are then given importance in the summary. This is an estimate, and it was not checked against manually marked speakers.

**Speech summary.** The best version of this model uses Whisper Large and describes each recording with five blocks of information.

| Block | Share |
|---|---:|
| Average of the final layer | 25% |
| Average of the three layers before it | 25% |
| Average of four slightly earlier layers | 15% |
| Variation of the last four layers over time | 20% |
| Difference between the main speaker's speech and the pauses | 15% |

**Adjustment.** Ridge regression estimates which part of each representation can be predicted from the recording quality and the pitch, and that part is removed. Two versions were tested, and they differ only in what is removed.

| Version | Effect Removed |
|---|---|
| Audio adjusted | Five quality measures, average pitch and variation in pitch |
| Fully adjusted | All of the above, along with gender and ethnicity |

**Balanced blocks.** Each block is scaled to the same length before its share is applied, so a block does not dominate only because it contains more numbers.

**Classifier and speaker pooling.** Logistic regression gives a score to every recording, and speakers are weighted equally even when they have different numbers of recordings. The scores of one person are then averaged to reach a single decision, using the natural boundary of 0.5 without adjusting it on the test speakers.

Two combinations of all four encoders were also tested. They performed well, but neither was clearly better than Whisper Large alone at classifying speakers.

> **Point to note:** The layers, the block shares and the combination weights of this model are fixed in advance in the program. There is no record of how they were chosen, so the results may be slightly optimistic if the same speakers influenced these choices. Section 11.7 explains why this matters.

---

## 9. Methodology: Training, Testing and State Discovery

### 9.1 Dividing the Speakers

If the same person appeared in both training and testing, the model could succeed by recognising the voice. For this reason, all the recordings and windows of a person always stay on one side.

```mermaid
flowchart TD
    A[141 Speakers, 275 Recordings] --> B[Five Parts Divided by Speaker]
    B --> C[Training Speakers<br/>Four Parts]
    B --> D[Test Speakers<br/>One Part]
    C --> E[Preparation<br/>Scaling and Screening]
    E --> F[Internal Check<br/>Training Length Chosen]
    F --> G[Final Training<br/>All Training Speakers]
    G --> H[Testing on Unseen Speakers]
    D --> H
    H --> I[Repeated 25 Times<br/>Five Parts, Five Random Orders]
```

Each part becomes the test group once, and the complete process is repeated with five different random orders. This gives 25 rounds, and the results are reported as the average of these rounds along with how much they varied.

### 9.2 Avoiding Data Leakage

Data leakage means that information from the test speakers reaches the model during training, which makes the results look better than they are. Scaling, screening, adjustment and state discovery are therefore learned from the training speakers only, and they are then applied to the test speakers.

The neural networks also need to know when to stop training. A small group of training speakers is kept aside for this decision, and the network is trained again on all the training speakers for the chosen length. The improved speech model uses fixed settings, so it does not have this internal check.

### 9.3 Training Settings

| Setting | Baseline Fusion | Segment-Level | Improved Speech (Best Version) |
|---|---|---|---|
| Optimiser | Adam | AdamW | Logistic regression solver |
| Learning rate | 0.0001 | 0.0003 | Not applicable |
| Batch size | 32 | 16 | Not applicable |
| Maximum training length | 100 epochs | 60 epochs | Not applicable |
| Stops after no improvement for | 10 epochs | 8 epochs | Not applicable |
| Dropout | 0.3 | 0.3 | Not applicable |
| Extra protection | One input is sometimes hidden | Some windows are sometimes hidden | Regularisation strength is fixed |
| Weight of learning from time | 0 or 0.5 | 0 or 0.5 | Not used |

### 9.4 Evaluation Measures

| Measure | Meaning |
|---|---|
| Recording AUC | How well single recordings from the two groups are separated, where 0.5 is guessing and 1.0 is perfect |
| Speaker AUC | The same measure after the recordings of each person are combined |
| Speaker accuracy | The share of speakers placed in the correct group |
| Sensitivity | The share of dementia speakers who are identified |
| Specificity | The share of comparison speakers who are identified |
| Correct order | How often the later recording of a person receives the higher score, where 50% is chance |

Accuracy is reported in two ways, and the difference between them is important. The **average accuracy per round** describes how a single trained model performs. The **combined accuracy** first averages the five repeated predictions for each person, so some errors cancel and the figure is usually higher. The first one is the more careful estimate.

### 9.5 Speech State Discovery

The aim is to learn whether speech moves through separate intermediate states or changes gradually. The number of states is not decided beforehand, so a single state is also accepted as a valid answer.

```mermaid
flowchart TD
    A[Speech Change Scores<br/>Training Recordings] --> B[Mixture Models<br/>One to Six States]
    B --> C[Fit Is Compared<br/>Extra States Are Penalised]
    C --> D{More Than One<br/>State Supported?}
    D -->|Yes| E[Stability and Time Order Are Studied]
    E --> F[Profile or Stage?<br/>Checked before Naming]
    D -->|No| G[Continuous Change<br/>No Stages Are Claimed]
```

A state found by the model would not be called mild cognitive impairment, because the dataset has no clinical labels to support such a name.

---

## 10. Tools and Techniques

### 10.1 Software and Libraries

| Category | Tool | How It Is Used |
|---|---|---|
| Programming | Python | The complete system is written in Python. |
| Data collection | gdown | It downloads the public recordings. |
| Data handling | Pandas, NumPy and openpyxl | They organise the speaker details, the features and the results. |
| Audio processing | SoundFile and SciPy | They load and convert the recordings and calculate the spectral features. |
| Voice analysis | Praat through Parselmouth | It measures the pitch, the steadiness and the clarity of the voice. |
| Speech to text | Faster-Whisper | It runs Whisper efficiently and gives the time of every word. |
| Deep learning | PyTorch | It builds and trains the neural networks. |
| Pretrained models | Hugging Face Transformers | It provides WavLM, Whisper and BERT. |
| Machine learning | Scikit-learn | It provides the simple models, the division of speakers and the evaluation measures. |
| Explainability | SHAP | It estimates how much each feature contributes to a prediction. |
| Interface | Flask, HTML, CSS and JavaScript | They run the live demonstration and the dashboard. |
| Charts | Matplotlib | It draws the figures. |
| Development | Git, GitHub and Pytest | They manage the versions and check that the system works correctly. |

### 10.2 Pretrained Models

| Model | Role | Used In |
|---|---|---|
| WavLM Base | Speech embeddings | All three stages |
| WavLM Large | Richer speech embeddings | Improved speech model |
| WavLM for Speaker Verification | Separates the main speaker from the interviewer | Improved speech model |
| Whisper Small | Transcription with word timings | Segment-level model, and speech detection in the improved model |
| Whisper Medium | Speech representations | Improved speech model |
| Whisper Large (Turbo) | Strongest speech representations | Improved speech model |
| BERT Base | Text embeddings | Baseline and segment-level models |

### 10.3 Reasons for the Main Choices

| Purpose | Choice | Reason |
|---|---|---|
| Representation | Frozen pretrained models | They have already learned from large collections, so a small dataset can still be used effectively. |
| Fusion | Small neural network | It combines sound and language without having too many weights to train. |
| Learning from time | Pairwise ranking | It needs only the order of two recordings, which suits approximate dates. |
| Comparison | Logistic regression and random forest | They show whether the complexity of a neural network is worthwhile. |
| State discovery | Gaussian mixture model with BIC | It compares different numbers of states and penalises unnecessary ones. |
| Explanation | SHAP and window removal | They show which features and which parts of a recording influence the result. |

---

## 11. Performance Analysis

### 11.1 Simple Reference Models

Simple models were tested first, because they show the level that a deep learning model has to exceed.

| Model | Input | Recording AUC |
|---|---|---:|
| Logistic Regression | Share of pauses and speech rate only | 0.575 ± 0.092 |
| Logistic Regression | Sound features | 0.585 ± 0.056 |
| Logistic Regression | Language features | 0.465 ± 0.080 |
| Random Forest | All measured features | 0.591 ± 0.081 |
| Support Vector Machine | All measured features | 0.598 ± 0.080 |
| Gradient Boosting | All measured features | 0.543 ± 0.075 |
| Random Forest | **Recording quality only** | **0.610 ± 0.068** |

The model that saw only the recording quality performed as well as the others. This was an important warning, since it means that measured features alone were not enough and that quality had to be controlled carefully.

### 11.2 Comparison of the Main Models

| Stage | Model | Input | Recording AUC | Speaker AUC | Average Speaker Accuracy |
|---|---|---|---:|---:|---:|
| Reference | Random Forest | Recording quality | 0.610 ± 0.068 | 0.658 ± 0.084 | 62.6% |
| Baseline | Fusion, groups only | Sound, text and features | 0.637 ± 0.079 | 0.644 ± 0.100 | 58.7% |
| Baseline | Fusion, groups and time | Sound, text and features | 0.628 ± 0.097 | 0.638 ± 0.115 | 56.4% |
| Segment-level | Attention, groups only | Sound and text | 0.674 ± 0.086 | 0.683 ± 0.113 | 58.9% |
| Segment-level | Attention, groups and time | Sound and text | 0.667 ± 0.089 | 0.673 ± 0.112 | 55.7% |
| Segment-level | Simple classifier on WavLM | Sound | 0.691 ± 0.079 | 0.733 ± 0.074 | 67.3% |
| Improved | Four encoders combined | Sound | 0.761 ± 0.079 | 0.837 ± 0.089 | 75.4% |
| Improved | Whisper Large, audio adjusted | Sound | 0.764 ± 0.067 | 0.844 ± 0.083 | 77.6% |
| Improved | **Whisper Large, fully adjusted** | Sound | **0.765 ± 0.066** | **0.849 ± 0.082** | **78.4%** |

The value after ± shows how much the result varied over the 25 rounds, and it is not a confidence interval.

The baseline fusion model was only slightly better or no better than recording quality alone. Studying short windows improved the result, although a simple classifier on WavLM performed better than the larger network. The greatest improvement came from the larger speech encoders, so with a small dataset, better pretrained representations helped more than a more complex network.

### 11.3 Classification of Speakers

The table below describes the best model after its five repeated predictions were combined.

| | Predicted Dementia | Predicted Comparison |
|---|---:|---:|
| **Actual Dementia (80)** | 64 | 16 |
| **Actual Comparison (61)** | 7 | 54 |

| Measure | Fully Adjusted | Audio Adjusted |
|---|---:|---:|
| Average accuracy per round | **78.4% ± 7.8%** | 77.6% ± 7.8% |
| Combined accuracy | 83.7% | 80.1% |
| Sensitivity | 80.0% | 76.3% |
| Specificity | 88.5% | 85.2% |
| Combined speaker AUC | 0.861 | 0.845 |
| Single recording accuracy | 72.0% | 70.2% |

The model identified 118 of the 141 speakers correctly in the combined result. It missed 16 dementia speakers and wrongly flagged 7 comparison speakers, so it is more likely to miss a case than to raise a false alarm. Using several recordings of a person is also more reliable than using one, as the accuracy for a single recording is only 72.0%.

### 11.4 Speech Before the Reported Symptoms

| Period | Dementia Speakers | Identified | Accuracy | AUC |
|---|---:|---:|---:|---:|
| 10 to 15 years before | 25 | 68.0% | 82.6% | 0.796 |
| 5 to 10 years before | 30 | 83.3% | 86.8% | 0.874 |
| 0 to 5 years before | 37 | 78.4% | 84.7% | 0.832 |
| After symptoms | 23 | 78.3% | 85.7% | 0.819 |

The model separated the groups even when the speech was recorded several years before the symptoms were reported, which suggests that speech may carry early information about the condition.

The accuracy column has to be read with care. The same 61 comparison speakers are used in every period, and most of them are classified correctly, so they raise the accuracy everywhere. The "Identified" column is more informative, and it shows that only 17 of the 25 speakers were found in the earliest period. The groups are also small, so the differences between the periods should not be treated as a trend.

### 11.5 Change in Speech Over Time

| Model | Correct Order | Trained on Order? |
|---|---:|---|
| Recording quality only | 44.3% | No |
| Improved speech model | 58.3% | No |
| Segment-level network | 58.7% | Yes |
| Simple classifier on WavLM | 68.0% | No |
| **Baseline fusion with time** | **70.3%** | Yes |

The baseline fusion model gave the best ordering. The result is unlikely to be chance, although the possible range is wide, from 59% to 81%, because only 31 speakers could be used. The result of the improved speech model is not distinguishable from chance.

Learning from time did not improve classification, as the recording AUC was 0.628 with it and 0.637 without it. A simple classifier also came close at 68.0% without being trained on the order, so the benefit of learning from time is promising but not yet proven. Time was used in training as well, so this result shows success at ordering recordings and does not independently prove impairment.

The speech of the same 31 people was also measured directly.

| Change from Earliest to Latest Recording | Average |
|---|---:|
| Overall speech rate | 9.0% slower |
| Speech rate without the pauses | 8.2% slower |
| Share of time spent speaking | 0.9% lower |

People spoke more slowly over time, mainly because the words themselves were slower and not because they paused more. The change is small and only just reaches the usual level of statistical significance, with a p-value of 0.047, so it should be treated as an early finding.

### 11.6 Contribution of Sound, Text and Attention

| Input to the Segment-Level Model | Mean Pooling AUC | Attention Pooling AUC |
|---|---:|---:|
| Text only | 0.587 | 0.588 |
| Sound only | 0.658 | 0.652 |
| Sound and text | 0.673 | 0.674 |
| Sound, text and time | 0.671 | 0.667 |

Sound was more useful than text. Combining the two improved the result by about 0.02, and it was better in 17 of the 25 rounds, so the language appears to add some information that the sound does not contain. Attention pooling and mean pooling performed almost equally, therefore the simpler method is sufficient here.

### 11.7 Reliability of the Results

A model can appear successful for the wrong reason, so several checks were carried out.

| Question | What Was Checked | Result |
|---|---|---|
| Is the model only detecting audio quality? | A model was trained on the five quality measures alone. | It reached an AUC of 0.610, which is well below the 0.765 of the improved model. |
| Does gender or ethnicity explain the result? | They were used alone, and their effect was then removed. | Alone they were no better than chance, and removing them did not lower the performance. |
| Is birth year a concern? | Birth year was added to the quality and personal details. | The AUC rose to 0.761, so age differences remain a **real concern**. |
| Does WavLM still work after adjusting for birth year? | The effect of quality, gender, ethnicity and birth year was removed. | The AUC of the simple classifier was 0.696, so useful information remained. |
| Can choosing the best layer mislead us? | The layer was chosen again using only the training speakers. | The AUC fell from 0.715 to 0.654, so choosing by test results gives a false improvement. |
| Is the order of recordings correct? | The order was compared with the original details. | 79 of the 82 entries were confirmed. |
| Does transcription affect the features? | Two sets of transcripts were compared. | Word counts agreed closely, but fillers and repetitions changed noticeably. |

Two questions remain open for the improved speech model. It has not been adjusted for birth year, and its settings were not selected through an internal check. The fifth check shows that such choices can matter, so its results still need confirmation on new speakers.

### 11.8 Explanation of the Predictions

**Influence of the measured features.** SHAP was applied to the random forest, and the influence was added up for each family of features.

| Family | Share of Influence |
|---|---:|
| Spectral | 63.7% |
| Voice | 14.7% |
| Timing | 11.7% |
| Language | 9.9% |

Spectral features had the largest total influence because there are many of them. When each feature is considered on its own, the timing features were the strongest, and the share of time spent in pauses was among the most influential. This model has an AUC of only 0.591, so the explanation describes a weak model and should not be read as a medical finding.

**Influence of the windows.** To check whether the attention weights are meaningful, the most important 20% of the windows were removed and the change in the prediction was measured.

| Model | Important Windows Removed | Random Windows Removed |
|---|---:|---:|
| Groups only | 0.154 | 0.070 |
| Groups and time | 0.131 | 0.065 |

Removing the important windows changed the prediction about twice as much as removing random ones. The attention therefore points to parts of the recording that the model really uses, even though it did not improve the accuracy.

### 11.9 Speech States

A single state was preferred in 24 of the 25 rounds, and two states were preferred in the remaining one. The data therefore does not support separate intermediate states, and dividing the score into stages would create boundaries that the data does not show.

The result does not prove that stages never exist. It applies only to the speech change score of the baseline model and to a small group of speakers, so a larger dataset may lead to a different conclusion.

### 11.10 System Testing

| Area | What Was Checked | Status |
|---|---|---|
| Speaker separation | Whether any speaker appears in both training and testing | Pass |
| Data leakage | Whether changing the test data affects the training or other predictions | Pass |
| Repeatability | Whether the saved baseline networks give the same predictions again | Pass |
| Reported results | Whether the published values match the saved predictions | Pass |
| Order of recordings | Whether pairs from the same period are left out | Pass |
| Privacy | Whether names appear in the interface | Pass |
| Embedding alignment | Whether each baseline embedding belongs to the right recording | Not completed |

In the latest run, 40 of the 41 automated checks passed. The remaining check could not be completed because it needs a data file that is not stored with the project, and it can be repeated once the file is generated again.

---

## 12. Prototype

The project has two interfaces, and both of them show anonymous speaker numbers instead of names.

### 12.1 Live Demonstration

```mermaid
flowchart LR
    A[User Selects<br/>a Recording] --> B[Audio Is Divided<br/>into Windows]
    B --> C[WavLM and BERT<br/>Process Each Window]
    C --> D[Simple Classifier]
    C --> E[Attention Network]
    D --> F[Result Is Compared<br/>with Other Speakers]
    E --> F
    G[Saved Score of the<br/>Improved Model] --> F
```

The user selects a recording and listens to it while the page shows each step of the analysis. It presents the windows, the response of the speech model, the transcript, the attention given to each window and the final scores. Every score comes from a model that never heard that person during training.

The segment-level models run live, but the score of the improved speech model is a saved result. Its trained classifiers are not stored, so it cannot analyse a new recording in the demonstration.

### 12.2 Dashboard

The dashboard presents the results of the baseline model, the personal trajectory of each speaker with recordings from different periods and a comparison of the three stages. The trajectories differ between people, which is why the project does not assume that decline is always steady.

---

## 13. Challenges and Limitations

| Challenge | What We Found | Response or Plan |
|---|---|---|
| Small dataset | Only 141 speakers are available, and just 31 of them can be used to study change over time. | The networks are kept small, and the study should be repeated with more speakers. |
| Approximate dates | The periods refer to reported symptoms and not to a medical diagnosis. | Only the order of recordings is used, and no exact date is predicted. |
| No clinical scores | The dataset has no memory test results or confirmed stages. | The score is described as a research measure and not as clinical severity. |
| Age differences | Birth year differs between the groups and may influence the result. | The improved model will be tested again after adjusting for birth year. |
| Fixed settings | There is no record of how the settings of the improved model were chosen. | The settings should be selected again using only the training speakers. |
| Recording conditions | Older interviews may differ in noise and sound quality. | The effect of quality is measured and removed using the training speakers. |
| Type of speakers | Most speakers are well-known men. | A more balanced dataset is needed before drawing wider conclusions. |
| Interviewer's voice | The interviewer can be heard in some recordings. | The improved model finds the main speaker automatically, although this was not checked by hand. |
| Transcription errors | Fillers and repetitions change when a different transcription is used. | The results that depend on these features are interpreted with care. |

**Responsible use.** The system must not be used to diagnose anyone. It was tested only on public interviews, it misses some people with dementia and wrongly flags others, and it has not been confirmed on a separate group of speakers.

---

## 14. Conclusion and Future Work

### Conclusion

The project brings sound, language and approximate time order together to study how speech changes in people with dementia. The improved speech model identified the correct group for 78.4% of unseen speakers on average, and it also worked on speech recorded before the reported symptoms. The baseline fusion model, which learned from time, placed the recordings of a person in the correct order 70.3% of the time, so no single model was best at both tasks.

No separate speech states were found, and the change is therefore better described as gradual in this dataset. The project also showed that strong pretrained representations helped more than a complex network, and that careful checking is as important as a high score.

### Future Work

1. The strong speech encoders will be combined with learning from time, so that one model can perform both tasks.
2. The improved model will be adjusted for birth year, and its settings will be chosen using only the training speakers.
3. The system will be tested on a new group of speakers, because this is the best way to confirm the results.
4. Text will be added to the improved model, since it gave a small benefit at the segment level.
5. Clinical scores will be included if they become available, as they are needed to confirm the medical meaning of the results.

---

## 15. Running the Project

This is the only section that contains commands and folder names.

### 15.1 What Is in the Repository

| Folder | Contents |
|---|---|
| `scripts/` | The numbered steps of the project, from downloading the data to drawing the figures |
| `src/mcd/` | The shared parts, such as the fusion network and the rules for dividing the speakers |
| `data/results/` | The saved predictions and result tables, kept separately for V2, V3 and V4 |
| `demo/` | The live demonstration |
| `dashboard/` | The dashboard, which opens directly in a browser |
| `tests/` | The automated checks |
| `docs/` | This document and the earlier design notes |

The audio and the large embedding files are not stored in the repository, so they have to be downloaded or generated again.

### 15.2 Installation

Python 3.10 or later is needed.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
pip install -r requirements.txt
pip install gdown pytest
```

### 15.3 Viewing the Results

The dashboard can be opened without any setup by opening `dashboard/index.html` in a browser. The live demonstration needs the audio, which is about 2.5 GB.

```bash
python scripts/00_download_audio.py    # downloads the audio
python scripts/20_segment_wavlm.py     # prepares the audio and the windows
python demo/server.py                  # then open http://localhost:8765
```

### 15.4 Repeating the Experiments

```bash
# Baseline fusion model (V2)
python scripts/06_train_baselines_v2.py
python scripts/07_train_joint_v2.py
python scripts/08_states_v2.py
python scripts/18_analyze_v2.py

# Segment-level model (V3)
python scripts/20_segment_wavlm.py
python scripts/21_segment_text.py
python scripts/25_train_v3_enhanced.py
python scripts/26_evaluate_v3_longitudinal.py

# Improved speech model (V4)
python scripts/31_extract_foundation_v4.py
python scripts/32_train_evaluate_v4.py
python scripts/33_analyze_v4_and_master.py

# Automated checks
python -m pytest tests
```

The baseline model also needs its saved embeddings, which are not included in the repository. A graphics card is recommended for extracting the features of the improved model, because the speech encoders are large. The [README](../README.md) contains the complete technical list of steps and results.

---

## 16. Common Questions

**Which accuracy should be quoted, 78.4% or 83.7%?**
The 78.4% figure should be given first, because it describes how a single trained model performs on average. The 83.7% figure combines five repeated predictions for each person, so it should always be explained when it is used.

**Does the system diagnose dementia?**
No, it only finds patterns that separate two groups in this dataset. A diagnosis needs medical tests and a qualified doctor.

**Can it predict when dementia will begin?**
No, because the dates are approximate and refer to reported symptoms. The system uses only the order of the recordings.

**Why was the pretrained model not trained further?**
There are only 141 speakers, and a large model would easily memorise them. Keeping the weights frozen makes the results more likely to hold for new people.

**Why are 2,865 windows not treated as 2,865 examples?**
Many windows come from the same person, so they are not independent. The number of speakers decides how much the model can really learn.

**Why does the best classifier not order the recordings well?**
The two tasks are different. The improved model learned what separates the groups, and it was never trained on how one person changes over time.

**Why is finding no separate states still a useful result?**
Many people assume that there must be fixed stages. Here the number of states was tested, and accepting the simpler answer is more honest than forcing the data into stages.

**What is the biggest weakness of the project?**
The dataset is small and birth year differs between the groups. The results should therefore be confirmed on a new and more balanced group of speakers.

---

## 17. Glossary

| Term | Meaning |
|---|---|
| Attention | A method that lets a network give more importance to some parts of the input |
| AUC | A measure of how well two groups are separated, where 0.5 is guessing and 1.0 is perfect |
| BIC | A score used to compare models, which penalises unnecessary complexity |
| Cross-validation | Repeated testing in which each part of the data becomes the test group once |
| Data leakage | Information from the test data reaching the model during training |
| Dropout | Randomly hiding some values during training, so the network does not depend on a few of them |
| Embedding | A list of numbers that represents speech or text |
| Epoch | One complete pass through the training data |
| Frozen model | A pretrained model whose weights are not changed |
| Jitter and shimmer | Small variations in the pitch and the loudness of the voice |
| Logistic regression | A simple method that turns several values into a probability |
| Mel-frequency coefficients | Numbers that describe the shape of a sound in a way that is close to human hearing |
| Pooling | Combining several windows or recordings into one summary |
| Ranking loss | A penalty that grows when two recordings are placed in the wrong order |
| Ridge regression | A method used here to estimate the effect of quality, so it can be removed |
| SHAP | A method that estimates how much each feature contributed to a prediction |
| Weak supervision | Learning from information that is useful but approximate |

---

## 18. References

1. S. de la Fuente Garcia, C. W. Ritchie, and S. Luz, "Artificial Intelligence, Speech, and Language Processing Approaches to Monitoring Alzheimer's Disease: A Systematic Review," *Journal of Alzheimer's Disease*, vol. 78, no. 4, pp. 1547–1574, 2020. [Link](https://doi.org/10.3233/JAD-200888)
2. K. C. Fraser, J. A. Meltzer, and F. Rudzicz, "Linguistic Features Identify Alzheimer's Disease in Narrative Speech," *Journal of Alzheimer's Disease*, vol. 49, no. 2, pp. 407–422, 2016. [Link](https://doi.org/10.3233/JAD-150520)
3. S. Luz et al., "Alzheimer's Dementia Recognition through Spontaneous Speech: The ADReSS Challenge," in *Proc. Interspeech*, 2020, pp. 2172–2176. [Link](https://doi.org/10.21437/Interspeech.2020-2571)
4. A. Balagopalan, B. Eyre, F. Rudzicz, and J. Novikova, "To BERT or Not To BERT: Comparing Speech and Language-based Approaches for Alzheimer's Disease Detection," in *Proc. Interspeech*, 2020, pp. 2167–2171. [Link](https://doi.org/10.21437/Interspeech.2020-2557)
5. E. Eyigoz, S. Mathur, M. Santamaria, G. Cecchi, and M. Naylor, "Linguistic Markers Predict Onset of Alzheimer's Disease," *EClinicalMedicine*, vol. 28, 2020. [Link](https://pmc.ncbi.nlm.nih.gov/articles/PMC7700896)
6. V. Berisha, S. Wang, A. LaCross, and J. Liss, "Tracking Discourse Complexity Preceding Alzheimer's Disease Diagnosis," *Journal of Alzheimer's Disease*, vol. 45, no. 3, pp. 959–963, 2015. [Link](https://pmc.ncbi.nlm.nih.gov/articles/PMC6922000)
7. S. Chen et al., "WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing," *IEEE Journal of Selected Topics in Signal Processing*, vol. 16, no. 6, pp. 1505–1518, 2022. [Link](https://doi.org/10.1109/JSTSP.2022.3188113)
8. A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, and I. Sutskever, "Robust Speech Recognition via Large-Scale Weak Supervision," in *Proc. ICML*, PMLR 202, 2023, pp. 28492–28518. [Link](https://proceedings.mlr.press/v202/radford23a.html)
9. S. Gite, "DementiaNet: A Longitudinal Spontaneous Speech Dataset for Dementia Screening," GitHub repository. [Link](https://github.com/shreyasgite/dementianet)
