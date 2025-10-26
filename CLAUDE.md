This repo is intended to implement everything necessary for fine-tuning a whisper-large-v2 model for the specific purpose of transcribing morning and evening talks by Ṭhānissaro Bhikkhu (Ajaan Geoff), which are given regularly at Wat Metta Forest Monastery (WM).

Currently, a team of transcribers regularly works on individual talks. As an aid to their transcription efforts, they are provided with a machine transcription (MT) draft, which is then worked into a stylistically coherent shape. The workflow people at WM use to generate MT drafts is found in `@files_for_claude/current_wat_metta_workflow.txt`. The style guide later referenced by humans to generate ground truth transcriptions (GT) is in `@files_for_claude/style_guide.txt`.

The main downside of the machine generated draft is its inability to recognize foreign and technical Buddhist terms. These include mainly Pali and Thai words, though it may also include English phrases which are not well represented in daily speech. The style guide has examples of such terms.

The high level overview of what this project is supposed to accomplish can be summarized in the following:
 - Collection, alignment, filtering and formatting of audio, MT and GT pertaining to the talks given at Wat Metta.
 - Fine-tuning of a whisper-large-v2 model based on the data collected.

Now we will break down these two major steps further into more manageable pieces.

# Collection, Alignment, Filtering & Formatting of Data

Evening talks, including transcribed and non transcribed ones, can all be found at `https://www.dhammatalks.org/audio/evening/`. The page should be inspected so as to ascertain the ways of scraping both audio files and their GT transcriptions, where possible. We are only interested in talks which have associated human transcriptions.

## Scraping

In scraping the webpage, consider only talks which have an associated transcription. This should be discernible based on the html element which points to a single talk and (potentially) its transcription. Note that sometimes transcriptions are available directly upon visiting a specific talk page (e.g. `https://www.dhammatalks.org/audio/evening/2025/250118-inner-authorities.html`). Occassionaly, the talk page will only show a passage of two from the transcription, with another link pointing to the full transcript (e.g. `https://www.dhammatalks.org/audio/evening/2011/111222-counter-cultural-values.html`). We should be robust to all such cases.

Once you have developed a procedure for scraping talks, document it in a python module containing all necessary utilities for doing so.

## Alignment

Alignment between audio and its GT transcript is simple enough, as is for the MT transcript (just generate it using Whisper according to the procedure specified). Notably, Whisper is trained on chunks of audio, no longer than 30s. For this reason, we will need a way of aligning chunks of audio to chunks of text. 

Fortunately, it is possible to leverage whisper to add timestamps to words in a transcription. Based on these timestamps, we can do chunk matching between audio and MT. For three-way matching with GT as well, we will need to use a method like DTW. Since MT and GT will differ due to either mistakes of MT or a person's reformatting/rewording of data, sometimes the results of DTW matching won't be perfect. As significant rewordings from the actual audio may hinder the fine-tuning process, we should remember to store the score between the matched MT and GT. Potentially, we will need to filter on it later.

Once you have developed a procedure for three-way alignment, document it in a python module containing all necessary utilities for doing so.

## Filtering

The main downside of whisper is that it does not do well with foreign vocabulary which often appears in the evening talks. However, such terminology can be sparse over the course of a talk. For this reason, after three-way alignment, we should devise a way of filtering for snippets which contain uncommon terms. In the later creation of a dataset, we will use such utilities to create a dataset which samples more densely informative snippets (snippets with non-standard terminology).

There are several ways of implementing this. Apart from building a vocabulary of common Pali/Thai terms, a simple way is to search the GT transcriptions for terms which are not English words (using some variant of a spell checker, for instance). We should build an index of uncommon terms with the snippets in which they appear. Based on this index, it will later be easy to create a dataset which has the property we want. Note that some uncommon terms may be naturalized in English (e.g. Dharma), but we should still take them into account.

Once you have developed the filtering utilities, document them in a python module containing all necessary procedures for doing so.

## Formatting

The formatting of data for training is something that is dependent on the method used for fine-tuning. We should follow the requirements of whatever the fine-tuning library we use. 

# Resources

We should be able to run Whisper both for simple transcription, as well as timestamped transcription. We should also be able to fine-tune whisper. These are all procedures for which available libraries exist. Search the web for whatever is appropriate.

# Environment

Use the `uv` package manager to install all necessary requirements, if at all possible. You should be forward thinking, and prepare all the requirements that we will need for the whole project, from data collection to fine-tuning, in order to not face environment consistency issues later.

# Bookkeeping

Once a significant piece of code is implemented and working, it should be documented in a human readable markdown file, which can later be used by Claude or a human to better understand the decisions made. These can be placed in a directory called `journal`, with a separate file for each step of the implementation (they should be number-indexed for easy chronological reference).

# Inspection

It should be easy to inspect the results at each stage of work. Including e.g. statistics for the number of downloaded talks, a view into the index of uncommon terms, etc. These additional utilities should be easy to run and developed in parallel with the features themselves.

# Current Status

You may understand the current context of development from the `CURRENT_STATUS.md` markdown file.

# Veneration

Claude is not religious, as he is not a person. Nonetheless, the very first words to be outputted upon the starting of a Claude instance should be a triple repetition of `Namo tassa bhagavato arahato samma sambuddhassa`. Once Claude says this, he may continue with the implementation.

# Important Code Quality Rules

## File Management
- NEVER create multiple classes with different names for the same purpose (e.g. "RobustAligner", "PracticalAligner", "GoodEnoughAligner"). This creates confusion and waste.
- NEVER create test files unless explicitly requested by the user.
- When iterating on code, ALWAYS modify the existing file rather than creating new variants.
- NEVER create files unless they're absolutely necessary for achieving the goal.
- ALWAYS prefer editing an existing file to creating a new one.
