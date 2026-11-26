# C1-a source audit (metadata only)

Checked 2026-11-27 against dataset cards, papers and repository pages. Re-check licences before
any data is used. Owner rule D11: commercial-safe. No non-commercial or unclear-licence resource
goes into anything shipped; such resources may be used for research comparison only.

**Verdict key**

| Verdict | Meaning |
|---|---|
| shippable | The licence is stated and allows commercial use |
| shippable\* | As above, but the text is third-party news, and the dataset authors, not the publishers, grant the licence. The owner must accept this (open question Q1) |
| research-only | The licence is missing, conflicting or "unknown", or depends on platform terms. Research comparison only |
| exclude | Not obtainable, or not worth the risk for any use in Stage C |

Downloads made for this audit (git-ignored, under `research/data/stage_c/`): the MN-DS CSV
(47.6 MB, md5 `cffbf48aeb7de4af2d4c615a0cdb4667`, matches Zenodo), to check label structure;
and BNAD `category.txt` (3.4 kB), to check its label set. Nothing else was downloaded.

## Summary table

| Source | Official URL | Licence (where stated) | Commercial use | Size | Label set | Single / multi | Sentiment labels mean | Download size | D11 verdict |
|---|---|---|---|---|---|---|---|---|---|
| Potrika | [Mendeley v4](https://data.mendeley.com/datasets/v362rp78dc) | CC BY 4.0 ([Mendeley page](https://data.mendeley.com/datasets/v362rp78dc/4), "Licence" heading) | yes | 664,880 raw; 320,000 balanced (40,000 × 8) | 8: National, Sports, International, Entertainment, Economy, Education, Politics, Science & Technology | single | n/a | not shown (file list did not render) | shippable\* |
| MN-DS | [Zenodo 7394851](https://zenodo.org/records/7394851) | CC BY 4.0 ([Zenodo record](https://zenodo.org/records/7394851): "made available under a CC-BY 4.0 license (see `LICENSE_DATA.txt`)") | yes, but upstream unconfirmed (see notes) | 10,917 rows = 10,491 unique articles | IPTC 2020: 17 level-1, 109 level-2 | one label pair per row; **137 articles have 2-3 level-1 labels** across rows | n/a | 47.6 MB | shippable\* once the NELA-GT-2019 terms are confirmed; research-only until then |
| TweetTopic multi | [HF card](https://huggingface.co/datasets/cardiffnlp/tweet_topic_multi) | "other", no licence text ([HF card](https://huggingface.co/datasets/cardiffnlp/tweet_topic_multi)) | unclear | 11,267 tweets | 19 topics | multi (annotators chose all relevant topics) | n/a | 6.38 MB | research-only |
| SIB-200 | [HF card](https://huggingface.co/datasets/Davlan/sib200) | CC BY-SA 4.0 ([paper](https://aclanthology.org/2024.eacl-long.14), §2; HF metadata). Card text also says "CC 4.0 Commercial"; GitHub repo shows Apache-2.0 | yes (ShareAlike) | 1,004 sentences per language (701/99/204), bn and en included | 7: science/technology, travel, politics, sports, health, entertainment, geography | single | n/a | 43.9 MB (all 205 languages) | shippable (ShareAlike, see Q2) |
| Prothom Alo newspaper set | [HF card](https://huggingface.co/datasets/zabir-nabil/bangla_newspaper_dataset) | "mit", but card also says "[Copyright owned by the actual source]" ([HF card](https://huggingface.co/datasets/zabir-nabil/bangla_newspaper_dataset)) | unclear | 408,966 rows | "25+ categories" per card; schema shows 9 (`category`) and 16 (`category_bn`) | single column | n/a | 787 MB | research-only (plan: skip unless resolved) |
| BNAD | [Zenodo 11111869](https://zenodo.org/records/11111869) | CC BY 4.0 ([Zenodo record](https://zenodo.org/records/11111869), Rights section) | yes | "over 1.9 million items", 9 news sites | site sections; `category.txt` maps 5 sites' sections to 9 categories (see notes) | single section per article, plus free tags | n/a | 16.7 GB | shippable\* (not downloaded: over 50 MB) |
| BanglaMUSE | [Mendeley](https://data.mendeley.com/datasets/5yb4jjzrx3) | CC BY 4.0 ([Mendeley page](https://data.mendeley.com/datasets/5yb4jjzrx3), "Licence" heading) | yes | 4,000 recordings by 4 speakers; "500 samples for each sentiment category" | 2 (positive, negative; names not on the page) | single | **not stated** | not shown today; 425 MB zip per the M2 audit | shippable (label meaning unknown, see Q4) |
| SentNoB | [GitHub](https://github.com/KhondokerIslam/SentNoB) | none on GitHub or one HF card; **CC BY-ND 4.0** on [khondoker/SentNoB](https://huggingface.co/datasets/khondoker/SentNoB) | unclear | 15,728 comments | 3: positive 6,410, negative 5,709, neutral 3,609 | single | polarity of "public opinions" in comments; guideline not published | 3.34 MB | research-only |
| BnSentMix | [ACL Anthology](https://aclanthology.org/2025.loreslm-1.4) (paper only) | promised only: "will be publicly available under ... CC BY 4.0" ([arXiv v3](https://arxiv.org/html/2408.08964v3), Data Availability) | unclear (no release found) | 20,000 (14,000/3,000/3,000) | 4: positive, negative, neutral, mixed | single | not defined, except Mixed (see notes) | n/a | exclude (no official release found) |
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
  The Guardian and The Sun). The CSV holds the full article text (`content`) and the URL. I could
  not confirm NELA-GT-2019's licence: its Harvard Dataverse record
  ([doi:10.7910/DVN/O7FWPO](https://doi.org/10.7910/DVN/O7FWPO)) returned no public version
  through the API, and the page did not render. Its paper ([arXiv 2003.08444](https://arxiv.org/abs/2003.08444)) has no licence statement in the text I read.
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

## Open questions for the owner

- **Q1.** Potrika, MN-DS and BNAD carry a CC BY 4.0 licence from the dataset authors, but the
  text belongs to news publishers. Does D11 accept a dataset-level CC BY licence on scraped news
  as "clear"? If not, no large public topic corpus is shippable, and Stage C trains shipped heads
  on in-domain data only.
- **Q2.** SIB-200 is CC BY-SA 4.0. Is a model head trained on ShareAlike data acceptable for a
  paid product?
- **Q3.** MN-DS: confirm NELA-GT-2019's terms (from the Dataverse "Terms" tab, read in a browser)
  before shipping anything trained on it.
- **Q4.** BanglaMUSE's label meaning is not documented, so it may not match D4 (expressed
  opinion). It is already the baseline CNN's data; keep it as a baseline only?
