from insurance_trends.services.preprocessing.cleaner import clean_text


def preprocess(posts):

    processed_posts = []

    for post in posts:

        post["clean_text"] = clean_text(
            post["text"]
        )

        processed_posts.append(post)

    return processed_posts
