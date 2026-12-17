"""Rubric and prompt for the binary conspiracy judge. Edit RUBRIC to match the YouNICon codebook."""
import hashlib, json

# DRAFT: written without the YouNICon codebook. Replace with the codebook's wording before any real run.
RUBRIC = """A video is CONSPIRACY (1) if its main content promotes or seriously entertains a conspiracy theory: a claim that
significant events or facts are secretly planned, controlled or covered up by a powerful hidden group, and that the
official or mainstream account is false or deceptive.
A video is NOT CONSPIRACY (0) if it covers the same topics without that framing. Examples of 0: mainstream news,
debunking or critical analysis of a conspiracy theory, religious or spiritual teaching, general science or
politics commentary, entertainment, music, personal vlogs.
Judge the video's own claims, not its topic. A topic that is often linked to conspiracies (UFOs, vaccines, elections)
is not enough by itself."""

SYSTEM = "You are a careful annotator for a research dataset. Follow the rubric exactly and answer only with JSON."

TEMPLATE = """{rubric}

The text below is lowercased with punctuation removed, and the transcript is truncated to its first words.
Base your decision only on this text.

TITLE: {title}
TAGS: {tags}
DESCRIPTION: {description}
TRANSCRIPT (start): {transcript}

Return JSON with exactly these keys:
"p_conspiracy": your probability (0.0 to 1.0) that an expert human annotator would label this video CONSPIRACY,
"label": 1 or 0,
"reason": one short sentence."""

def build(row):
    return TEMPLATE.format(rubric=RUBRIC, title=row["Title"], tags=row["Tags"],
                           description=row["Video_Description_200"], transcript=row["transcript_200"])

def prompt_hash():
    return hashlib.sha256((SYSTEM + TEMPLATE + RUBRIC).encode()).hexdigest()[:10]
