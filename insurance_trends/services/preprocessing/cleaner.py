import re
import emoji


def clean_text(text):

    text = text.lower()
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = emoji.replace_emoji(text, replace="")

    # hashtags: keep the word, drop the '#'
    text = re.sub(r"#(\w+)", r" \1 ", text)

    # keep letters, digits and hyphens (so 'top-up', 'mis-sold', '24x7' survive)
    text = re.sub(r"[^a-z0-9\s-]", " ", text)

    # drop hyphens that are not inside a word
    text = re.sub(r"(?<![a-z0-9])-|-(?![a-z0-9])", " ", text)

    text = re.sub(r"\s+", " ", text)
    return text.strip()
