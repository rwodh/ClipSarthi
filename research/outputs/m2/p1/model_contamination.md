# ASR candidates: training data and contamination

Checked on 15 November 2026. "Card" means the model's Hugging Face model card at the revision shown. Nothing here was taken from memory unless marked so.

## What counts as contamination here

| Evaluation set | A model is contaminated if it was trained on |
| --- | --- |
| SIB-Fleurs `ben_Beng` | FLEURS Bengali. The SIB-Fleurs splits are the FLEURS splits: 742 of our 989 sentences (1,484 of 2,137 recordings) are in FLEURS **train**, 71 (187) in dev, 176 (466) in test. |
| BanglaMUSE | BanglaMUSE itself (published December 2025). |
| Either | Text that repeats our evaluation sentences, for example OpenSLR 53 transcripts. |

Measured overlap (`contamination_overlap.json`): of our 1,989 evaluation sentences, **none** matches any of the 109,225 distinct OpenSLR 53 transcripts after strict normalisation. The two evaluation sets share no sentence with each other.

## Model table

| Model (revision) | Training data stated on the card | FLEURS | OpenSLR 53 | BanglaMUSE | Licence | Contamination |
| --- | --- | --- | --- | --- | --- | --- |
| `openai/whisper-base` (`e37978b9`) | 680,000 h of audio and transcripts "collected from the internet"; no datasets named | Not named | Not named | Predates it | Apache-2.0 | **Unknown, cannot be ruled out.** Web-scale data is not itemised. |
| `openai/whisper-large-v3` (`06f233fe`) | 1M h weakly labelled plus 4M h pseudo-labelled by large-v2; no datasets named | Not named | Not named | Predates it | Apache-2.0 | **Unknown, cannot be ruled out.** |
| `openai/whisper-large-v3-turbo` (`41f01f3f`) | "Training Data: No information provided"; a pruned, fine-tuned large-v3 | Not named | Not named | Predates it | MIT | **Unknown, cannot be ruled out.** |
| `arijitx/wav2vec2-xls-r-300m-bengali` (`45ed7c70`) | Fine-tuned on OpenSLR 53 (first 95%); optional 5-gram LM from IndicCorp | No | **Yes** | Predates it | Apache-2.0 | **Flagged, usable.** Trained on OpenSLR 53, but zero sentence overlap with our sets. Use without the LM. |
| `bangla-speech-processing/BanglaASR` (`89c3a1b9`) | Whisper-small fine-tuned on Common Voice Bangla (about 40k train clips) | No | No | Predates it | MIT | **Clean per card** (inherits the Whisper unknown). |
| `bengaliAI/tugstugi_bengaliai-asr_whisper-medium` (`da605cc1`) | **Card is empty** (licence line only) | Undocumented | Undocumented | Predates it | Apache-2.0 | **Hold.** Training data must be confirmed from the authors' competition write-up before use. |
| `facebook/mms-1b-all` (`3d33597e`) | Card lists `google/fleurs`; fine-tuned on 1,162 languages | **Yes** | Not named | Predates it | CC BY-NC 4.0 | **Contaminated on SIB-Fleurs.** Exclude, or score only on the 653 recordings from FLEURS dev and test. Not usable in the product (non-commercial). |
| `facebook/seamless-m4t-v2-large` (`5f8cc790`) | Not itemised on the card; FLEURS used for evaluation | Not named | Not named | Predates it | CC BY-NC 4.0 | **Unknown.** Research reference only (non-commercial). |
| `hishab/titu_stt_bn_fastconformer` (`993316b1`) | About 18,333 h MegaBNSpeech: pseudo-labelled news, talk shows | No | No | Predates it | CC BY-NC 4.0 | **Clean per card.** Research reference only (non-commercial). |
| `ai4bharat/indic-conformer-600m-multilingual` (`2a77d305`) | Card not readable without login (gated) | Unverified | Unverified | Unverified (updated Oct 2026) | MIT | **Hold** until the card is read with an approved account. |
| `ai4bharat/indicwav2vec_v1_bengali` (`d5fd90a4`) | Card not readable without login (gated) | Unverified | Unverified | Predates it | MIT | **Hold.** |

"Predates it" means the model repository was last changed before BanglaMUSE was published (December 2025), according to the last-modified date from the Hugging Face API. The latest of these is `hishab/titu_stt_bn_fastconformer` (November 2024). The one exception is `ai4bharat/indic-conformer-600m-multilingual`, last changed in October 2026.

## Notes

- **Whisper and FLEURS.** OpenAI's paper reports FLEURS as a zero-shot evaluation set (from memory, not from the card). That is a statement of intent, not proof that no FLEURS audio or text is in web-scale training data. All Whisper-family results on SIB-Fleurs should carry this caveat. BanglaMUSE is newer than every Whisper checkpoint, so it is the cleaner test for them.
- **SIB-Fleurs ships its own ASR output** from Whisper large-v3 and SeamlessM4T v2. These are useful as a sanity check of our numbers, with the same caveats.
- **Reporting rule.** Every ASR result table carries the contamination column above. For SIB-Fleurs, WER is also reported separately for recordings from FLEURS train and from FLEURS dev plus test; a model that is much better on the train part is suspect. The manifest column `fleurs_split` supports this.

## Proposed P2 line-up (for approval)

| Role | Model | Why |
| --- | --- | --- |
| App baseline | `openai/whisper-base` | What ClipSarthi runs today |
| Replication | `openai/whisper-large-v3` | Published BanglaMUSE WER 0.687 |
| Replication | `arijitx/wav2vec2-xls-r-300m-bengali` | Published BanglaMUSE WER 0.276 |
| Product candidate | `openai/whisper-large-v3-turbo` | Smaller and faster than large-v3, permissive licence |
| Product candidate | `bangla-speech-processing/BanglaASR` | Whisper-small size, Bangla fine-tune, permissive licence |

Held back: `tugstugi` Whisper-medium (undocumented training data). Excluded from the main results: MMS (FLEURS-trained, non-commercial).
