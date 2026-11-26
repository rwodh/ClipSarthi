# C1-a source audit (metadata only)

Checked 2026-11-27 (first pass) and 2026-11-27 (addendum) against dataset cards, papers and
repository pages. Re-check licences before any data is used.

## D11 rule (owner, 2026-11-27)

> A dataset licence that is **clearly stated by the dataset** (e.g. CC BY 4.0, CC BY-SA 4.0)
> counts as clear for training shipped models, **with attribution**. **Missing, "other",
> conflicting or unreleased = research-only.** Research-only resources may be used for
> research comparison, never in anything shipped.

**Verdict key**

| Verdict | Meaning |
|---|---|
| shippable | A licence is clearly stated by the dataset and allows commercial use. Attribution (and ShareAlike for CC BY-SA) is required |
| research-only | The licence is missing, "unknown", "other", conflicting, unreleased, or depends on platform terms |

Judgement calls are marked in the notes: where the card, paper and repository say different
things, I say which statement I relied on, so the owner can overrule.

Downloads made for this audit (git-ignored, under `research/data/stage_c/`): the MN-DS CSV
(47.6 MB, md5 `cffbf48aeb7de4af2d4c615a0cdb4667`, matches Zenodo), to check label structure;
and BNAD `category.txt` (3.4 kB), to check its label set. The addendum downloaded nothing: only
cards, metadata APIs and papers were read.

## Summary table

| Source | Official URL | Licence (where stated) | Commercial use | Size | Label set | Single / multi | Sentiment labels mean | Download size | D11 verdict |
|---|---|---|---|---|---|---|---|---|---|
| Potrika | [Mendeley v4](https://data.mendeley.com/datasets/v362rp78dc) | CC BY 4.0 ([Mendeley page](https://data.mendeley.com/datasets/v362rp78dc/4), "Licence" heading) | yes | 664,880 raw; 320,000 balanced (40,000 × 8) | 8: National, Sports, International, Entertainment, Economy, Education, Politics, Science & Technology | single | n/a | not shown (file list did not render) | **shippable** (CC BY 4.0, attribution) |
| MN-DS | [Zenodo 7394851](https://zenodo.org/records/7394851) | CC BY 4.0 ([Zenodo record](https://zenodo.org/records/7394851): "made available under a CC-BY 4.0 license (see `LICENSE_DATA.txt`)") | yes, but upstream unconfirmed (see notes) | 10,917 rows = 10,491 unique articles | IPTC 2020: 17 level-1, 109 level-2 | one label pair per row; **137 articles have 2-3 level-1 labels** across rows | n/a | 47.6 MB | **shippable** (CC BY 4.0, attribution). Caveat: the upstream NELA-GT-2019 terms could not be read (see notes) |
| TweetTopic multi | [HF card](https://huggingface.co/datasets/cardiffnlp/tweet_topic_multi) | "other", no licence text ([HF card](https://huggingface.co/datasets/cardiffnlp/tweet_topic_multi)) | unclear | 11,267 tweets | 19 topics | multi (annotators chose all relevant topics) | n/a | 6.38 MB | **research-only** ("other") |
| SIB-200 | [HF card](https://huggingface.co/datasets/Davlan/sib200) | CC BY-SA 4.0 ([paper](https://aclanthology.org/2024.eacl-long.14), §2; HF metadata). Card text also says "CC 4.0 Commercial"; GitHub repo shows Apache-2.0 | yes (ShareAlike) | 1,004 sentences per language (701/99/204), bn and en included | 7: science/technology, travel, politics, sports, health, entertainment, geography | single | n/a | 43.9 MB (all 205 languages) | **shippable** (CC BY-SA 4.0: attribution + ShareAlike). Judgement call: see notes |
| Prothom Alo newspaper set | [HF card](https://huggingface.co/datasets/zabir-nabil/bangla_newspaper_dataset) | "mit", but card also says "[Copyright owned by the actual source]" ([HF card](https://huggingface.co/datasets/zabir-nabil/bangla_newspaper_dataset)) | unclear | 408,966 rows | "25+ categories" per card; schema shows 9 (`category`) and 16 (`category_bn`) | single column | n/a | 787 MB | **research-only** (conflicting: MIT vs "copyright owned by the actual source") |
| BNAD | [Zenodo 11111869](https://zenodo.org/records/11111869) | CC BY 4.0 ([Zenodo record](https://zenodo.org/records/11111869), Rights section) | yes | "over 1.9 million items", 9 news sites | site sections; `category.txt` maps 5 sites' sections to 9 categories (see notes) | single section per article, plus free tags | n/a | 16.7 GB | **shippable** (CC BY 4.0, attribution; not downloaded: over 50 MB) |
| BanglaMUSE | [Mendeley](https://data.mendeley.com/datasets/5yb4jjzrx3) | CC BY 4.0 ([Mendeley page](https://data.mendeley.com/datasets/5yb4jjzrx3), "Licence" heading) | yes | 4,000 recordings by 4 speakers; "500 samples for each sentiment category" | 2 (positive, negative; names not on the page) | single | **not stated** | not shown today; 425 MB zip per the M2 audit | **shippable** (CC BY 4.0, attribution). Label meaning unknown: see Q2 |
| SentNoB | [GitHub](https://github.com/KhondokerIslam/SentNoB) | none on GitHub or one HF card; **CC BY-ND 4.0** on [khondoker/SentNoB](https://huggingface.co/datasets/khondoker/SentNoB) | unclear | 15,728 comments | 3: positive 6,410, negative 5,709, neutral 3,609 | single | polarity of "public opinions" in comments; guideline not published | 3.34 MB | **research-only** (missing on two copies, CC BY-ND on one: conflicting) |
| BnSentMix | [ACL Anthology](https://aclanthology.org/2025.loreslm-1.4) (paper only) | promised only: "will be publicly available under ... CC BY 4.0" ([arXiv v3](https://arxiv.org/html/2408.08964v3), Data Availability) | unclear (no release found) | 20,000 (14,000/3,000/3,000) | 4: positive, negative, neutral, mixed | single | not defined, except Mixed (see notes) | n/a | **research-only** (unreleased: no data to use; the plan's Mixed diagnostic is unavailable, see notes) |
| SST-2 | [HF card](https://huggingface.co/datasets/stanfordnlp/sst2) | "unknown" ([HF card](https://huggingface.co/datasets/stanfordnlp/sst2)) | unclear | 67,349 / 872 / 1,821 (test labels hidden) | 2: negative, positive | single | "Sentiment of the opinion" in a review sentence (expressed opinion) | 3.34 MB | research-only |
| tweet_eval (sentiment) | [HF card](https://huggingface.co/datasets/cardiffnlp/tweet_eval) | "unknown" overall; sentiment subset "Creative Commons Attribution 3.0 Unported" plus Twitter ToS ([HF card](https://huggingface.co/datasets/cardiffnlp/tweet_eval)) | unclear (platform terms) | 45,615 / 2,000 / 12,284 | 3: negative, neutral, positive | single | not defined on the card (SemEval-2017 Task 4) | 14.2 MB (all 11 subsets) | research-only |

## Notes per source

### Potrika

- Version 4, published 7 Nov 2022, DOI 10.17632/v362rp78dc.4. Paper: [arXiv 2210.09389](https://arxiv.org/abs/2210.09389) (paper licence CC BY 4.0).
- Single-label: the abstract calls it "a large single-label Bangla news article textual dataset".
  The paper does not say how the category was assigned beyond "category←fetch category from
  content" (Algorithm 2), presumably the site section.
- Rights in the text: the ethics statement says "The reuse of article text from Bangladesh's
  online newspaper complies with the terms of use. All the articles were acquired with the
  consent of the people, groups or organizations." The newspapers' terms themselves are not
  quoted.
- Mendeley's site-wide footer reserves rights "including those for text and data mining, AI
  training", then adds "For all open access content, the Creative Commons licensing terms apply."
  The dataset is CC BY 4.0, so the CC terms apply.
- File sizes: not visible on the page as fetched.

### MN-DS

- Paper: Petukhova and Fachada, *Data* 2023, 8(5), 74, [doi:10.3390/data8050074](https://doi.org/10.3390/data8050074); [arXiv 2212.12061](https://arxiv.org/abs/2212.12061).
  Zenodo v1, 3 Dec 2022. The MaRDI page lists DOI `10.5281/zenodo.7394850` (the concept DOI); the
  record is 7394851.
- **Level-1 multi-label status (verified in the data).**
  - Paper: "the news article is assigned to exactly one category" (second level), and Table 1's
    level-1 counts sum to 10,917. The data file has one `category_level_1` and one
    `category_level_2` column per row.
  - Data file: no cell holds more than one label. But `data_id` has only 10,491 unique values in
    10,917 rows. 392 articles appear in 2-4 rows, each row with a different level-2 label;
    content and URL are identical across those rows. **137 articles carry 2 or 3 distinct
    level-1 labels.** Most common pairs: education + religion and belief (10),
    environment + human interest (7), human interest + society (7),
    economy, business and finance + labour (6), lifestyle and leisure + sport (6).
  - So an article **can** carry more than one level-1 label (1.3% of articles do). But the data
    **does not prove absence**: articles were drawn at random until each level-2 category had
    about 100 articles, and "one article was processed by one coder". A label an article lacks
    was simply not checked. In the plan's 1/0/? scheme: positives = all level-1 labels of the
    article (rows merged by `data_id`); negatives = none; everything else unknown.
  - Consequence for C1: merge rows by `data_id` before mapping, or the same text appears with
    conflicting single labels and leaks across splits.
- Upstream: articles come from NELA-GT-2019 (1.12 M articles, 260 outlets, including the BBC,
  The Guardian and The Sun). The CSV holds the full article text (`content`) and the URL.
- **NELA-GT-2019 licence: retried, still not confirmed. No licence text exists in anything I
  could read, so there is nothing to quote.** What each source returned (2026-11-27):
  - Harvard Dataverse record [doi:10.7910/DVN/O7FWPO](https://doi.org/10.7910/DVN/O7FWPO): the
    dataset page and the DOI redirect return HTTP 202 with an empty body. The public API shows
    only the shell of the record (id 3769044, publication date 2020-03-20, publisher Harvard
    Dataverse). `versions` returns an empty list; `:latest-published`, `1.0` and a Dataverse search
    for the DOI return nothing (404, 404 and 0 hits); the `:draft` version needs a login (401);
    the file endpoint returns 404. So the Terms of Use / licence field, which lives in a dataset
    version, is not readable without a browser or account. This looks like an unpublished or
    withdrawn version history, but I cannot say which.
  - The paper ([arXiv 2003.08444](https://arxiv.org/abs/2003.08444), HTML v2, read in full): no
    licence, terms, copyright or redistribution statement. It says only "The NELA-GT-2019
    dataset can be found at: https://doi.org/10.7910/DVN/O7FWPO". The "License" on that page is
    arXiv's, for the paper.
  - The code repository the paper names, [MELALab/nela-gt-2019](https://github.com/MELALab/nela-gt-2019):
    README has no licence or terms and the repository has no LICENSE file; it only links to the
    Dataverse page.
  - Under D11 rule B, MN-DS is judged on its own licence, which is clearly stated (CC BY 4.0). The
    unreadable NELA-GT-2019 terms are flagged here as a caveat, not as a blocker. The data
    does hold full news text from outlets such as the BBC and The Guardian, whose rights
    nobody has addressed. If the owner wants this cleared, the Terms tab has to be read in a
    browser (see Q1).
- The commercial-use restriction mentioned in the MN-DS paper is about a different dataset
  (L33-Yahoo), not MN-DS.

### TweetTopic multi

- Paper: Antypas, Ushio and Camacho-Collados, COLING 2022, [aclanthology 2022.coling-1.299](https://aclanthology.org/2022.coling-1.299). The GitHub repo `cardiffnlp/tweet-topic-21` returns 404.
- No licence statement in the paper text. The tweets fall under X/Twitter's terms.
- Annotation: workers were asked "to annotate the relevant (possibly multiple) topics to the
  tweet", five per tweet; a label is kept if "suggested by at least two annotators"; tweets with no
  label reaching two votes were dropped. So an unchosen topic is a usable negative: fewer than 2
  of 5 annotators chose it. Split sizes: train_coling2022 5,731 + test_coling2022 5,536 = 11,267.
- Labels: arts_&_culture, business_&_entrepreneurs, celebrity_&_pop_culture,
  diaries_&_daily_life, family, fashion_&_style, film_tv_&_video, fitness_&_health,
  food_&_dining, gaming, learning_&_educational, music, news_&_social_concern, other_hobbies,
  relationships, science_&_technology, sports, travel_&_adventure, youth_&_student_life.

### SIB-200

- Paper (EACL 2024, §2): "The dataset will be released under CC BY-SA 4.0 licence." HF metadata:
  `cc-by-sa-4.0`. The card's prose says "The licensing status of the data is CC 4.0 Commercial",
  and the GitHub repo sidebar shows Apache-2.0 (probably for the code). I treat CC BY-SA 4.0 as
  the data licence, as the paper states it. The licence of the FLORES-200 source sentences was
  not checked in this audit.
- **Judgement call for the owner.** The three statements name different licences, which the
  literal D11 wording ("conflicting = research-only") could catch. I marked it shippable because
  the paper and the Hub metadata both say CC BY-SA 4.0, and all three statements permit
  commercial use. On the strictest reading it would be research-only; the rest of Stage C does not
  depend on it (SIB-200 is a 1,004-sentence cross-check set, not a main training source).
- Already used in M2 (via SIB-Fleurs).

### Prothom Alo newspaper set (Zabir Al Nazi)

- Kaggle copy: `furcifer/bangla-newspaper-dataset` (page did not render). GitHub baseline:
  [zabir-nabil/bangla-news-rnn](https://github.com/zabir-nabil/bangla-news-rnn) (MIT, same copyright note).
- The MIT licence covers the compilation; the card says the text's copyright stays with
  Prothom Alo. Not cleared for shipping.
- Category count conflict: "25+ categories" in prose, 9 and 16 distinct values in the schema.

### BNAD

- Zenodo v2, DOI 10.5281/zenodo.11111869. Paper: Data in Brief, Dec 2024 (not read: the DOAJ page
  returned 403).
- Fields per the description: title, content, time, tags, meta, category.
- `category.txt` (52 rows, sites ManabZamin, JanaKantha, DhakaTribuneBangla, ekattorTv, ittefaq)
  maps site sections to 9 unified categories: বাংলাদেশ (Bangladesh/national), খেলা (sports),
  শিক্ষা (education), আন্তর্জাতিক (international), বিনোদন (entertainment),
  তথ্য ও প্রযুক্তি (IT and technology), রাজনীতি (politics), অর্থনীতি (economy),
  স্বাস্থ্য (health). The description also names tourism and the arts, but the mapping file does
  not include them. Health is the useful addition over Potrika.
- Files: 9 JSONL files from 297 MB to 4.3 GB, 16.7 GB in all. Not downloaded (over 50 MB). Ask
  before any download.
- No statement about the newspapers' permission on the Zenodo page.

### BanglaMUSE

- Version 1, 15 Dec 2025, DOI 10.17632/5yb4jjzrx3.1. No paper linked from the page.
- Label meaning: **not stated.** The page says only that the sentences span "events, emotions,
  personal experiences, and general statements". So a label may reflect the content's emotion,
  not an expressed opinion.

### SentNoB

- Paper: Islam et al., Findings of EMNLP 2021, [aclanthology 2021.findings-emnlp.278](https://aclanthology.org/2021.findings-emnlp.278).
- Licence: GitHub has no LICENSE file (the URL returns 404) and no licence in the README;
  [sustcsenlp/bn_sentiment_noisy_dataset](https://huggingface.co/datasets/sustcsenlp/bn_sentiment_noisy_dataset)
  has none; [khondoker/SentNoB](https://huggingface.co/datasets/khondoker/SentNoB) says
  `cc-by-nd-4.0` (this account appears to belong to the first author, but that is not confirmed).
  NoDerivatives plus missing licences elsewhere = unclear.
- Meaning: built "by collecting public opinions"; comments on news and videos from 13 domains.
  Three annotators chose among Strong Negative, Moderate Negative, Neutral, Moderate Positive and
  Strong Positive; majority vote, with the two intensities merged. Fleiss' kappa 0.53. The
  "detailed annotation guidelines" are not published in the paper, so opinion versus content is
  not stated explicitly. These are comments reacting to something, so expressed opinion is the
  likely reading.

### BnSentMix

- No official data or code link in the paper (arXiv v3 or ACL). A third-party HF set
  (`asfaqur/bn_code_mix_sentiment_dataset`) merges BnSentMix with other sets into 3 classes; it is
  not the official release.
- Script: Roman (Latin) Bangla mixed with English; cleaning removes all non-ASCII characters.
- Meaning: no guideline is given. The only definition: "the mixed sentiment represents instances
  where both positive and negative sentiments are conveyed within different parts of the text."
  Mixed is 9.2% of samples.
- **BnSentMix is unreleased** (the paper says the dataset "will be publicly available"; no data
  link exists). So **the plan's BnSentMix Mixed diagnostic (section 3: "does the segment model
  give weight to both polarities on a mixed comment?") is unavailable.** Nothing else in the
  plan depends on it: video-level Mixed is tuned and evaluated on C2 labels only. Roman-script
  Banglish transfer, which BnSentMix was the only public source for, cannot be tested from
  public data either.

### SST-2

- Card: "Complete sentence expressing an opinion about a film", label "Sentiment of the opinion".
  Source: Rotten Tomatoes reviewers. Binary SST drops neutral sentences.
- The official page (nlp.stanford.edu/sentiment) refused the connection; GLUE pages returned no
  text. No licence found anywhere.

### tweet_eval (sentiment)

- Card: "each subset has its own license"; "All of the datasets require complying with Twitter
  Terms Of Service and Twitter API Terms Of Service". Sentiment subset: CC BY 3.0 Unported, citing
  a Google Groups post. The [GitHub README](https://github.com/cardiffnlp/tweeteval) says it is
  "released without any restrictions but restrictions may apply to individual tasks ... or
  Twitter".

## English topic sources (C1-a addendum)

Goal: an English source that is shippable under rule B. Found by (a) reading the publisher's own
licence field (Kaggle API `licenseName`, Hugging Face card YAML, card text) and (b) listing Hub
datasets by licence tag (`license:cc0-1.0`, `cc-by-4.0`, `cc-by-sa-4.0`, `cc-by-3.0`,
`cc-by-sa-3.0`, `mit`, `apache-2.0`) with English text classification and the search words
topic, news and category. No data was downloaded. Same columns as the main table; the "Sentiment
labels mean" column is n/a for all of these.

| Source | Official URL | Licence (where stated) | Commercial use | Size | Label set | Single / multi | Download size | D11 verdict |
|---|---|---|---|---|---|---|---|---|
| **News Category Dataset** (Misra, HuffPost 2012-2022) | [Kaggle](https://www.kaggle.com/datasets/rmisra/news-category-dataset); [author page](https://rishabhmisra.github.io/publications/); paper [arXiv 2209.11429](https://arxiv.org/abs/2209.11429) | "Attribution 4.0 International (CC BY 4.0)": field `licenseName` of the author's Kaggle record, read from the [Kaggle metadata API](https://www.kaggle.com/api/v1/datasets/view/rmisra/news-category-dataset). The Hub mirror [heegyu/news-category-dataset](https://huggingface.co/datasets/heegyu/news-category-dataset) also shows `cc-by-4.0` | yes (CC BY 4.0). The author asks users to cite the paper and "link to rishabhmisra.github.io/publications as the source" | 209,527 records (Hub viewer; "around 210k") | 42 categories. Kaggle description gives the top 15: POLITICS 35,602; WELLNESS 17,945; ENTERTAINMENT 17,362; TRAVEL 9,900; STYLE & BEAUTY 9,814; PARENTING 8,791; HEALTHY LIVING 6,694; QUEER VOICES 6,347; FOOD & DRINK 6,340; BUSINESS 5,992; COMEDY 5,400; SPORTS 5,077; BLACK VOICES 4,583; HOME & LIVING 4,320; PARENTS 3,955. The full list needs the 87 MB file | single ("category: category in which the article was published") | 87.3 MB (87,295,572 bytes; **not downloaded: over 50 MB**) | **shippable** (CC BY 4.0, attribution) |
| CNN News Articles 2011-2022 | Original: [Kaggle hadasu92/cnn-articles-after-basic-cleaning](https://www.kaggle.com/datasets/hadasu92/cnn-articles-after-basic-cleaning). Hub copy: [AyoubChLin/CNN_News_Articles_2011-2022](https://huggingface.co/datasets/AyoubChLin/CNN_News_Articles_2011-2022) | Kaggle API: "CC0: Public Domain". Hub card: `license: apache-2.0`. Both permissive | yes | 32,218 train + 5,686 test (Hub card); "around 38000 lines" (Kaggle) | 6: business, entertainment, health, news, politics, sport | single | 264.9 MB (Kaggle total; **not downloaded**) | **shippable** (stated by the uploader, not CNN: see notes) |
| iab-news-classification | [mdonigian/iab-news-classification](https://huggingface.co/datasets/mdonigian/iab-news-classification) | `license: mit` (card YAML) | yes | 106,280 articles | 35 IAB Content Taxonomy 3.1 Tier-1 categories | single | not shown on the card (not read) | **shippable under rule B, low trust** (see notes) |
| DBpedia 14 | [fancyzhx/dbpedia_14](https://huggingface.co/datasets/fancyzhx/dbpedia_14) | Card: "licensed under the terms of the Creative Commons Attribution-ShareAlike License and the GNU Free Documentation License"; YAML `cc-by-sa-3.0` | yes (ShareAlike) | 560,000 train + 70,000 test | 14 DBpedia ontology classes, 40,000 per class (names in `classes.txt`, not read) | single | 119.4 MB (download size in card YAML) | **shippable**, but a poor fit (see notes) |
| WOS-46985 (TopicNet preparation) | [TopicNet/WOS-46985](https://huggingface.co/datasets/TopicNet/WOS-46985) | `license: cc-by-4.0`; card: "The official version 6 release declares CC BY 4.0" | yes | 46,972 retained abstracts | 134 classes, 7 parent areas | single | not read | **shippable**, but a poor fit (see notes) |
| AG News | [fancyzhx/ag_news](https://huggingface.co/datasets/fancyzhx/ag_news) | `license: unknown` (card YAML) | unclear | 120,000 train + 7,600 test | 4: World, Sports, Business, Sci/Tech | single | 19.8 MB | **research-only** (unknown) |
| BBC News | [SetFit/bbc-news](https://huggingface.co/datasets/SetFit/bbc-news) | No licence field. Card: "All rights, including copyright, in the content of the original articles are owned by the BBC." | no grant stated | 2,225 | 5: business, entertainment, politics, sport, tech | single | 10.2 MB | **research-only** (no licence) |
| 20 Newsgroups | [SetFit/20_newsgroups](https://huggingface.co/datasets/SetFit/20_newsgroups) | No licence field or text | unclear | 18,846 | 20 | single | 23.7 MB | **research-only** (missing) |
| Yahoo Answers Topics | [community-datasets/yahoo_answers_topics](https://huggingface.co/datasets/community-datasets/yahoo_answers_topics) | `license: unknown`; card body "[More Information Needed]" | unclear | 1.46 M | 10 | single | 533 MB | **research-only** (unknown) |
| Reuters-21578 | [ucirvine/reuters21578](https://huggingface.co/datasets/ucirvine/reuters21578) | Hub metadata: `other` (card text not read) | unclear | not read | not read | not read | not read | **research-only** ("other") |
| TopicNet/Reuters, valurank/Topic_Classification | [TopicNet/Reuters](https://huggingface.co/datasets/TopicNet/Reuters), [valurank/Topic_Classification](https://huggingface.co/datasets/valurank/Topic_Classification) | Custom licence tags (`topicnet`, `valurank`) with no licence text on the cards | unclear | 21,576 / 22,463 | 90 / 120 topics | mixed / single | 11.2 MB / 112 MB | **research-only** (custom tag, no text) |
| SIB-200 (English part) | [Davlan/sib200](https://huggingface.co/datasets/Davlan/sib200) | CC BY-SA 4.0 (see the main table and its judgement call) | yes (ShareAlike) | 1,004 English sentences (701/99/204) | 7 topics | single | 43.9 MB (all languages) | **shippable** (judgement call) |

### Notes on the English rows

- **Recommended English shippable source: the News Category Dataset.** It is the only large
  English topic set found whose publisher states a permissive licence, it has 42 labelled
  sections, and it covers exactly the topics the Bangla news sets lack (food, travel, wellness and
  health, style and beauty, home and living, business, sports, entertainment). Limits:
  - Short text only: a headline plus a short description. A video transcript is far longer, so
    expect domain shift.
  - The labels are HuffPost sections, not our taxonomy. Several (QUEER VOICES, BLACK VOICES,
    PARENTING, PARENTS, COMEDY, WEIRD NEWS) need a mapping decision or a drop. The full 42-label
    list has to be read from the 87 MB file, which I did not download.
  - The licence is the author's. The text is HuffPost's; the Kaggle description says only "This
    dataset was collected from HuffPost" and does not discuss HuffPost's rights. Rule B treats
    the stated CC BY 4.0 as clear.
- **CNN News Articles:** permissive on both the original Kaggle record (CC0) and the Hub copy
  (Apache-2.0), consistent. Only 6 labels, and "news" is a catch-all rather than a topic. CNN's
  copyright in the articles is not mentioned. Useful as a second English check, not a main
  source.
- **iab-news-classification:** MIT, but the card says "Labels are LLM-generated, not
  human-verified" (GPT-5-nano through the OpenAI Batch API). The article text comes from Common
  Crawl CC-NEWS and a crawler, with no statement about the source sites' rights. Rule B makes it
  shippable on licence alone; I would not rely on the labels without a hand check.
- **DBpedia 14 and WOS-46985:** the licences are clear, but the labels are entity types
  (DBpedia ontology classes) and scientific subject areas, not video topics. Not worth using
  beyond a sanity check.
- **BBC, 20 Newsgroups, AG News, Yahoo Answers, Reuters-21578:** well-known benchmarks that fail
  rule B. The BBC card states that the BBC owns the copyright and grants nothing.
- **No English spoken-style or transcript topic corpus with a stated permissive licence was
  found.** Not audited individually: TED talk tag sets, MediaSum, the Spotify Podcast Dataset
  (restricted), YouTube-8M (labels only). The in-domain C2 set remains the only test of spoken
  content.
- Hub licence tags are chosen by uploaders, and mirrors can differ from the originals. For
  every row above I used the publisher's record where I could reach it (Kaggle API for the News
  Category and CNN sets).

## Open questions for the owner

Answered by D11 rule B: whether a dataset-level CC BY licence on scraped news counts as clear
(yes), and whether CC BY-SA is acceptable for training shipped heads (yes, with attribution).
Remaining:

- **Q1.** NELA-GT-2019 (the upstream of MN-DS) has no readable licence: its Dataverse record
  shows no published versions. If you want this cleared before MN-DS is used for shipped
  training, someone has to open the record's Terms tab in a browser. Under rule B it is not
  required.
- **Q2.** BanglaMUSE's label meaning is not documented, so it may not match D4 (expressed
  opinion). It is already the baseline CNN's data; keep it as a baseline only?
- **Q3.** SIB-200: do you accept the judgement call (shippable on the paper's and Hub metadata's
  CC BY-SA 4.0), or apply "conflicting" strictly (research-only)?
- **Q4.** iab-news-classification: shippable on licence, but its labels came from an LLM. Use only
  after a hand check, or exclude?
